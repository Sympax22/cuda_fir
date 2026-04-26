#include <cstddef>

/**
 * @brief CPU reference FIR filter implementation.
 *
 * Computes y[n] = sum_{k=0}^{M-1} h[k] * x[n-k] with zero-padding
 * for boundary conditions (x[n] = 0 for n < 0).
 *
 * @param[in]  x  Input signal, length N
 * @param[in]  N  Number of input/output samples
 * @param[in]  h  Filter coefficients, length M
 * @param[in]  M  Number of filter taps
 * @param[out] y  Output signal, length N
 */
void fir_cpu(const float* x, 
             const size_t N,
             const float* h, 
             const size_t M,
             float* y)
{
    for(size_t n = 0; n < N; n++)
    {
        y[n] = 0.0f;
        for(size_t m = 0; m < M && m <= n; m++)
        {
            y[n] += (h[m] * x[n-m]);
        }
    }

    return;
}