#include <cstddef>

#include "fir.hpp"
#include "gpu.hpp"

__global__ void fir_naive_kernel(const float* x, std::size_t N,
                                 const float* h, std::size_t M,
                                 float* y)
{
    // static_cast here in case N is larger than 2^31-1, which is the maximum value of an int
    std::size_t n {static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x};
    if (n < N)
    {
        float acc{0.0f};
        for (std::size_t m{0}; m < M && m <= n; m++)
        {
            acc += (h[m] * x[n - m]);
        }
        y[n] = acc;
    }
}

void fir_naive(const float* x, std::size_t N,
               const float* h, std::size_t M,
               float* y)
{
    if (N == 0)
    {
        return;
    }
    
    // Allocate memory on the GPU.
    float* d_x { nullptr };
    float* d_h { nullptr };
    float* d_y { nullptr };
    GPU_CHECK(gpuMalloc(&d_x, N * sizeof(float)));
    GPU_CHECK(gpuMalloc(&d_h, M * sizeof(float)));
    GPU_CHECK(gpuMalloc(&d_y, N * sizeof(float)));

    // Copy x and h to the GPU.
    GPU_CHECK(gpuMemcpy(d_x, x, N * sizeof(float), gpuMemcpyHostToDevice));
    GPU_CHECK(gpuMemcpy(d_h, h, M * sizeof(float), gpuMemcpyHostToDevice));

    // Apply kernel function.
    constexpr unsigned int kThreadsPerBlock{256};
    const unsigned int numBlocks { static_cast<unsigned_int>( (N + kThreadsPerBlock - 1) / kThreadsPerBlock ) }; 
    fir_naive_kernel<<<numBlocks, kThreadsPerBlock>>>(d_x, N, d_h, M, d_y);

    // Check for errors.
    GPU_CHECK(gpuGetLastError());
    GPU_CHECK(gpuDeviceSynchronize()); // Wait for the kernel and report errors from its execution.

    // Copy result back to CPU.
    GPU_CHECK(gpuMemcpy(y, d_y, N * sizeof(float), gpuMemcpyDeviceToHost));

    // Free the memory we allocated.
    GPU_CHECK(gpuFree(d_x));
    GPU_CHECK(gpuFree(d_h));
    GPU_CHECK(gpuFree(d_y));
}