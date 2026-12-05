// include/gpu.h
#pragma once

#if defined(USE_HIP)
    #include <hip/hip_runtime.h>
    #define gpuMalloc             hipMalloc
    #define gpuMemcpy             hipMemcpy
    #define gpuMemcpyHostToDevice hipMemcpyHostToDevice
    #define gpuError_t            hipError_t
    #define gpuSuccess            hipSuccess
    #define gpuGetErrorString     hipGetErrorString

#elif defined(USE_CUDA)
    #include <cuda_runtime.h>
    #define gpuMalloc             cudaMalloc
    #define gpuMemcpy             cudaMemcpy
    #define gpuMemcpyHostToDevice cudaMemcpyHostToDevice
    #define gpuError_t            cudaError_t
    #define gpuSuccess            cudaSuccess
    #define gpuGetErrorString     cudaGetErrorString
#else
    #error "Define USE_CUDA or USE_HIP"
#endif