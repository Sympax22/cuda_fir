#include "fir.hpp"

void fir_cpu(const float* x,
             const std::size_t N,
             const float* h,
             const std::size_t M,
             float* y)
{
    for(std::size_t n = 0; n < N; n++)
    {
        float acc {0.0f};
        for(std::size_t m = 0; m < M && m <= n; m++)
        {
            acc += (h[m] * x[n - m]);
        }
        y[n] = acc;
    }
}