#pragma once

#include <cstddef>

/**
 * @brief CPU reference FIR filter implementation.
 *
 * @details Computes y[n] = sum_{k=0}^{M-1} h[k] * x[n-k] with zero-padding
 * for boundary conditions (x[n] = 0 for n < 0).
 *
 * @param[in]  x  Input signal, length N
 * @param[in]  N  Number of input/output samples
 * @param[in]  h  Filter coefficients, length M
 * @param[in]  M  Number of filter taps
 * @param[out] y  Output signal, length N
 */
void fir_cpu(const float* x, std::size_t N,
             const float* h, std::size_t M,
             float* y);

/**
 * @brief Naive GPU FIR filter implementation.
 *
 * @details Computes the same result as fir_cpu on the GPU, using one
 * thread per output sample. All pointers are host pointers; device
 * memory is allocated and freed internally. Exits the program if a
 * GPU call fails.
 *
 * @param[in]  x  Input signal, length N
 * @param[in]  N  Number of input/output samples
 * @param[in]  h  Filter coefficients, length M
 * @param[in]  M  Number of filter taps
 * @param[out] y  Output signal, length N
 */
void fir_naive(const float* x, std::size_t N,
               const float* h, std::size_t M,
               float* y);