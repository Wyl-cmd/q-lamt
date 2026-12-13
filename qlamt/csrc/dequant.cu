#include <torch/types.h>
#include <pybind11/pybind11.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

// 解包：packed uint8 (rows, in/4) -> float (rows, in)，每字节 4 个 2-bit 码 {-1,0,1}
// 每个线程处理 4 个元素
__global__ void unpack_kernel(const unsigned char* __restrict__ packed,
                              float* __restrict__ out,
                              int rows, int inn) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;   // 字节索引
    int total = rows * (inn / 4);
    if (idx >= total) return;
    unsigned char b = packed[idx];
    int r = idx / (inn / 4);
    int c = (idx % (inn / 4)) * 4;
    float* dst = out + (long)r * inn + c;
    dst[0] = (float)((int)(b & 3)) - 1.0f;
    dst[1] = (float)((int)((b >> 2) & 3)) - 1.0f;
    dst[2] = (float)((int)((b >> 4) & 3)) - 1.0f;
    dst[3] = (float)((int)((b >> 6) & 3)) - 1.0f;
}

torch::Tensor unpack2bit(torch::Tensor packed, int64_t inn) {
    TORCH_CHECK(packed.is_cuda() && packed.dtype() == torch::kUInt8, "packed must be cuda uint8");
    TORCH_CHECK(packed.is_contiguous(), "packed must be contiguous");
    int rows = packed.size(0);
    auto out = torch::empty({rows, inn}, packed.options().dtype(torch::kFloat32));
    int total = rows * (inn / 4);
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    unpack_kernel<<<blocks, threads>>>(
        packed.data_ptr<unsigned char>(),
        out.data_ptr<float>(),
        rows, (int)inn);
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("unpack2bit", &unpack2bit, "unpack 2-bit ternary codes to bf16");
}
