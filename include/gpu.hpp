// include/gpu.hpp
#pragma once

#include <cstdlib>  // std::exit, EXIT_FAILURE
#include <cstdio>   // std::fprintf, stderr

#if defined(USE_HIP)
    #include <hip/hip_runtime.h>
    #define gpuDeviceSynchronize  hipDeviceSynchronize
    #define gpuError_t            hipError_t
    #define gpuFree               hipFree
    #define gpuGetErrorString     hipGetErrorString
    #define gpuGetLastError       hipGetLastError
    #define gpuMalloc             hipMalloc
    #define gpuMemcpy             hipMemcpy
    #define gpuMemcpyDeviceToHost hipMemcpyDeviceToHost
    #define gpuMemcpyHostToDevice hipMemcpyHostToDevice
    #define gpuSuccess            hipSuccess

#elif defined(USE_CUDA)
    #include <cuda_runtime.h>
    #define gpuDeviceSynchronize  cudaDeviceSynchronize
    #define gpuError_t            cudaError_t
    #define gpuFree               cudaFree
    #define gpuGetErrorString     cudaGetErrorString
    #define gpuGetLastError       cudaGetLastError
    #define gpuMalloc             cudaMalloc
    #define gpuMemcpy             cudaMemcpy
    #define gpuMemcpyDeviceToHost cudaMemcpyDeviceToHost
    #define gpuMemcpyHostToDevice cudaMemcpyHostToDevice
    #define gpuSuccess            cudaSuccess
#else
    #error "Define USE_CUDA or USE_HIP"
#endif

#define GPU_CHECK(call)                                      \
    do                                                       \
    {                                                        \
        gpuError_t gpu_check_err_ = (call);                  \
        if (gpu_check_err_ != gpuSuccess)                    \
        {                                                    \
            std::fprintf(stderr,                             \
                         "%s:%d: %s failed: %s\n",           \
                         __FILE__,                           \
                         __LINE__,                           \
                         #call,                              \
                         gpuGetErrorString(gpu_check_err_)); \
            std::exit(EXIT_FAILURE);                         \
        }                                                    \
    } while (0)
