# -*- coding: utf-8 -*-
"""CTF 状态机：命令归一化、响应判定、外部状态块、输出压缩。

设计目的：2.13bpw 的模型无法可靠维护长链路状态，把这些确定性逻辑放到 harness，
模型每轮只看到"浓缩状态 + 一条下一步建议"。
"""
from __future__ import annotations

import hashlib
import json
import re
import urllib.parse

# ---------------------------------------------------------------- 归一化
ENCODINGS = ("utf-8",)


def _decode_once(s: str) -> str:
    try:
        return urllib.parse.unquote(s)
    except Exception:
        return s


def normalize_command(cmd: str) -> str:
    """把等价写法归一：URL 解码（最多 3 次）、去空白、参数排序、去引号。"""
    s = cmd.strip()
    for _ in range(3):
        t = _decode_once(s)
        if t == s:
            break
        s = t
    s = re.sub(r"\s+", " ", s)
    s = s.replace('"', "").replace("'", "")
    # 对 URL 的 query 排序
    m = re.search(r"https?://[^\s]+", s)
    if m:
        url = m.group(0)
        p = urllib.parse.urlsplit(url)
        if p.query:
            q = "&".join(sorted(p.query.split("&")))
            url2 = urllib.parse.urlunsplit((p.scheme, p.netloc, p.path, q, p.fragment))
            s = s.replace(url, url2)
    return s


def cmd_fingerprint(cmd: str) -> str:
    return hashlib.md5(normalize_command(cmd).encode("utf-8", "ignore")).hexdigest()[:12]


# ---------------------------------------------------------------- 响应判定
SQL_ERR = re.compile(r"(SQL syntax|SQLSTATE|mysql_fetch|You have an error in your SQL|"
                     r"Warning: mysqli|ORA-\d{4,}|PostgreSQL.*ERROR|sqlite.*error)", re.I)
WAF = re.compile(r"(403 Forbidden|406 Not Acceptable|WAF|blocked by|security policy|Access Denied)", re.I)
FORM = re.compile(r"<form[^>]*>.*?(password|passwd|pwd)", re.I | re.S)
REDIR = re.compile(r"^(301|302|303|307|308)\b|^Location:\s*\S+", re.I | re.M)
TIME_DELAY = re.compile(r"real\s+(\d+)m([\d.]+)s|took\s+([\d.]+)\s*s", re.I)


def classify(output: str, baseline_len: int | None = None) -> str:
    """把一次工具输出判定成枚举。"""
    o = output or ""
    if not o.strip():
        return "empty"
    if SQL_ERR.search(o):
        return "sql_error"
    if WAF.search(o):
        return "waf_block"
    if REDIR.search(o[:400]):
        return "redirect"
    m = TIME_DELAY.search(o)
    if m:
        try:
            sec = float(m.group(1) or 0) * 60 + float(m.group(2) or m.group(3) or 0)
            if sec >= 3:
                return "time_delay"
        except Exception:
            pass
    if FORM.search(o):
        return "form_page"
    if baseline_len:
        d = abs(len(o) - baseline_len) / max(baseline_len, 1)
        if d > 0.15:
            return "length_changed"
        return "length_same"
    if re.search(r"HTTP/\d\.\d\s+200", o):
        return "http_200"
    return "text"


VERDICT_HINT = {
    "sql_error": "这是 SQL 报错，不是注入成功。下一步应调整：注释符（-- / # / /**/）、"
                 "引号闭合、列数（order by N）、参数位置（GET/POST/Cookie）、或换 DB 方言函数。",
    "waf_block": "被 WAF 拦了。下一步换编码/分块/大小写/内联注释，或改参数位置。",
    "length_changed": "响应长度明显变化，可能是布尔条件生效；用 1=1 / 1=2 做对照确认。",
    "length_same": "响应长度基本一致，布尔条件未生效；换闭合方式或参数。",
    "time_delay": "出现时间延迟，疑似时间盲注生效；用不同 sleep 值复验。",
    "form_page": "这是表单页，先确认提交点与参数名，再测注入。",
    "redirect": "发生跳转，先记录 Location 和跳转后页面。",
    "empty": "命令没有输出，检查目标可达性/参数格式。",
    "http_200": "200 正常返回，先看正文关键标记再决定。",
    "text": "普通文本输出，提取关键信息后决定下一步。",
}


# ---------------------------------------------------------------- 状态
class CTFState:
    def __init__(self, target: str):
        self.target = target
        self.endpoints: dict[str, str] = {}     # path -> 首次判定
        self.params: dict[str, set] = {}        # path -> 参数名
        self.payloads: dict[str, str] = {}      # 指纹 -> 判定
        self.verdicts: list[dict] = []
        self.baseline: dict[str, int] = {}      # path?param -> 长度

    def observe(self, cmd: str, out: str) -> dict:
        fp = cmd_fingerprint(cmd)
        # 提取 URL 与参数
        m = re.search(r"https?://([^\s/]+)(/[^\s?]*)?(?:\?([^\s]*))?", out + " " + cmd)
        path = ""
        if m:
            path = m.group(2) or "/"
            if m.group(3):
                for kv in m.group(3).split("&"):
                    k = kv.split("=")[0]
                    if k:
                        self.params.setdefault(path, set()).add(k)
        base = None
        if path and path in self.baseline:
            base = self.baseline[path]
        verdict = classify(out, base)
        if path and path not in self.baseline and verdict in ("http_200", "form_page", "text"):
            self.baseline[path] = len(out or "")
        self.endpoints.setdefault(path, verdict) if path else None
        self.payloads[fp] = verdict
        rec = {"cmd": cmd, "fp": fp, "path": path, "verdict": verdict}
        self.verdicts.append(rec)
        return rec

    def is_duplicate(self, cmd: str) -> bool:
        return cmd_fingerprint(cmd) in self.payloads

    def summary(self, max_items: int = 8) -> str:
        eps = ", ".join(f"{k}:{v}" for k, v in list(self.endpoints.items())[:max_items]) or "-"
        last = self.verdicts[-3:]
        hist = "; ".join(f"{v['verdict']}@{v['path'] or '-'}" for v in last) or "-"
        return (f"[状态] 目标={self.target}\n"
                f"端点={eps}\n"
                f"已尝试 payload 数={len(self.payloads)}（指纹去重）\n"
                f"最近判定={hist}")

    def next_hint(self) -> str:
        if not self.verdicts:
            return "先抓首页，确认表单/参数。"
        v = self.verdicts[-1]["verdict"]
        return VERDICT_HINT.get(v, "根据上一步输出继续。")

    def compact_output(self, out: str, limit: int = 600) -> str:
        """只回传判定 + 关键片段，避免原始 HTML 撑爆上下文。"""
        v = classify(out)
        head = (out or "")[:limit]
        return f"[判定={v}] {VERDICT_HINT.get(v, '')}\n[片段] {head}"
