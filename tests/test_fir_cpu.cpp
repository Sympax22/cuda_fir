#include <gtest/gtest.h>
#include <algorithm>

extern "C" 
{
    #include "fir.h"
}

TEST(fir_cpu, ImpulseResponse)
{
    size_t const N = 4;
    float const x[N] = {1.0f, 0.0f, 0.0f, 0.0f};

    size_t const M = 3;
    float const h[M] = {0.50f, 0.25f, 0.125f};

    float y[N] = {0.0f};

    fir_cpu(x,N, h,M, y);

    EXPECT_NEAR(y[0], 0.5f,   1e-6f);
    EXPECT_NEAR(y[1], 0.25f,  1e-6f);
    EXPECT_NEAR(y[2], 0.125f, 1e-6f);
    EXPECT_NEAR(y[3], 0.0f,   1e-6f);
}

TEST(fir_cpu, AllOnes)
{
    size_t const N = 256;
    float x[N]; std::fill(x, x + N, 1.0f);

    size_t const M = 3;
    float const h[M] = {0.50f, 0.25f, 0.125f};

    float y[N]; std::fill(y, y + N, 0.0f);

    fir_cpu(x,N, h,M, y);

    float partial_sum = 0.0f; 

    for (size_t i = 0; i < N; i++)
    {   
        if (i < M)
        {
            partial_sum += h[i];
        }
        
        EXPECT_NEAR(y[i], partial_sum, 1e-6f); 
    }
}

TEST(fir_cpu, ZeroInput)
{
    size_t const N = 256;
    float x[N]; std::fill(x, x + N, 0.0f);

    size_t const M = 3;
    float const h[M] = {0.50f, 0.25f, 0.125f};

    float y[N]; std::fill(y, y + N, 0.0f);

    fir_cpu(x,N, h,M, y);

    for (size_t i = 0; i < N; i++)
    {   
        EXPECT_EQ(y[i], 0.0f); 
    }
}

TEST(fir_cpu, SingleTap)
{
    size_t const N = 256;
    float x[N]; std::fill(x, x + N, 1.0f);

    size_t const M = 1;
    float const h_val = 42.0f;
    float const h[M] = {h_val};
    
    float y[N]; std::fill(y, y + N, 0.0f);

    fir_cpu(x,N, h,M, y);

    for (size_t i = 0; i < N; i++)
    {   
        EXPECT_NEAR(y[i], h_val*x[i], 1e-6f); 
    }
}