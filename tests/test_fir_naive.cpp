#include <gtest/gtest.h>
#include <algorithm>
#include <cmath>
#include <vector>

#include "fir.hpp"
#include "random.hpp"

TEST(fir_naive, ImpulseResponse)
{
    std::size_t const N{4};
    float const x[N] = {1.0f, 0.0f, 0.0f, 0.0f};

    std::size_t const M{3};
    float const h[M] = {0.50f, 0.25f, 0.125f};

    float y[N] = {0.0f};

    fir_naive(x,N, h,M, y);

    EXPECT_NEAR(y[0], 0.5f,   1e-6f);
    EXPECT_NEAR(y[1], 0.25f,  1e-6f);
    EXPECT_NEAR(y[2], 0.125f, 1e-6f);
    EXPECT_NEAR(y[3], 0.0f,   1e-6f);
}

TEST(fir_naive, AllOnes)
{
    std::size_t const N{256};
    float x[N]; std::fill(x, x + N, 1.0f);

    std::size_t const M{3};
    float const h[M] = {0.50f, 0.25f, 0.125f};

    float y[N]; std::fill(y, y + N, 0.0f);

    fir_naive(x,N, h,M, y);

    float partial_sum {0.0f};

    for (std::size_t i = 0; i < N; i++)
    {   
        if (i < M)
        {
            partial_sum += h[i];
        }
        
        EXPECT_NEAR(y[i], partial_sum, 1e-6f); 
    }
}

TEST(fir_naive, ZeroInput)
{
    std::size_t const N{256};
    float x[N]; std::fill(x, x + N, 0.0f);

    std::size_t const M{3};
    float const h[M] = {0.50f, 0.25f, 0.125f};

    float y[N]; std::fill(y, y + N, 0.0f);

    fir_naive(x,N, h,M, y);

    for (std::size_t i = 0; i < N; i++)
    {   
        EXPECT_EQ(y[i], 0.0f); 
    }
}

TEST(fir_naive, SingleTap)
{
    std::size_t const N{256};
    float x[N]; std::fill(x, x + N, 1.0f);

    std::size_t const M{1};
    float const h_val{42.0f};
    float const h[M] = {h_val};
    
    float y[N]; std::fill(y, y + N, 0.0f);

    fir_naive(x,N, h,M, y);

    for (std::size_t i = 0; i < N; i++)
    {   
        EXPECT_NEAR(y[i], h_val*x[i], 1e-6f); 
    }
}

TEST(fir_naive, MatchesCpu)
{
    for (std::size_t N : {0, 1, 10, 255, 257, 1000, 1'000'000})
    {
        for (std::size_t M : {1, 3, 64, 300})
        {
            // fill x (length N) and h (some M) with random values
            std::vector<float> x { random_vector(N, 0) };
            std::vector<float> h { random_vector(M, 1) };

            // run fir_cpu into y_cpu, fir_naive into y_gpu
            std::vector<float> y_cpu(N);
            std::vector<float> y_gpu(N);

            fir_cpu(  x.data(), N, h.data(), M, y_cpu.data());
            fir_naive(x.data(), N, h.data(), M, y_gpu.data());
            
            // EXPECT_NEAR on every element
            const float tol = 1e-6f * M;
            unsigned int mismatches{0};

            for(std::size_t i{0}; i < N; i++)
            {
                if (std::fabs(y_cpu[i] - y_gpu[i]) > tol)
                {
                    mismatches++;
                }
            }
            EXPECT_EQ(mismatches, 0u) << "N = " << N << ", M = " << M;
        }
    }
}