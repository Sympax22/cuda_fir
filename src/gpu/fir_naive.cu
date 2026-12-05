#include <cstddef>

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