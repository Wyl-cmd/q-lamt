// Pure CUDA C API (no torch headers), called via ctypes.
// Unpack 2-bit ternary codes -> float, then inverse Hadamard + signs.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>

#define BLOCK 1024

__global__ void unpack_kernel(const unsigned char* __restrict__ packed,
                              float* __restrict__ out,
                              int rows, int inn) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int per_row = inn / 4;
    int total = rows * per_row;
    if (idx >= total) return;
    unsigned char b = packed[idx];
    int r = idx / per_row;
    int c = (idx - r * per_row) * 4;
    float* dst = out + (long)r * inn + c;
    dst[0] = (float)((int)(b & 3)) - 1.0f;
    dst[1] = (float)((int)((b >> 2) & 3)) - 1.0f;
    dst[2] = (float)((int)((b >> 4) & 3)) - 1.0f;
    dst[3] = (float)((int)((b >> 6) & 3)) - 1.0f;
}

// One block per 1024-element chunk: in-place FWHT in shared memory
__global__ void fwht_kernel(float* __restrict__ w, const float* __restrict__ signs,
                            const __half* __restrict__ scales, int rows, int inn) {
    __shared__ float buf[BLOCK];
    int nb = inn / BLOCK;
    int bid = blockIdx.x;           // row * nb + block
    int r = bid / nb;
    int b = bid - r * nb;
    int tid = threadIdx.x;          // 0..1023
    float* row = w + (long)r * inn + (long)b * BLOCK;
    int per_row_scales = inn / 128;
    float d = __half2float(scales[(long)r * per_row_scales + (long)b * (BLOCK / 128) + (tid >> 7)]);
    buf[tid] = row[tid] * d;
    __syncthreads();
    for (int h = 1; h < BLOCK; h <<= 1) {
        int idx = tid;
        int partner = idx ^ h;
        if (partner > idx) {
            float a = buf[idx], c = buf[partner];
            buf[idx] = a + c;
            buf[partner] = a - c;
        }
        __syncthreads();
    }
    row[tid] = buf[tid] * rsqrtf((float)BLOCK) * signs[(long)b * BLOCK + tid];
}

extern "C" __declspec(dllexport) void pq2_dequant(const unsigned char* packed,
                                                  const float* signs,
                                                  const __half* scales,
                                                  float* out,
                                                  int rows, int inn) {
    int total = rows * (inn / 4);
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    unpack_kernel<<<blocks, threads>>>(packed, out, rows, inn);
    int nb = inn / BLOCK;
    fwht_kernel<<<rows * nb, BLOCK>>>(out, signs, scales, rows, inn);
}
