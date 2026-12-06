# cuda_fir

Interview training project — implementing a FIR filter in CUDA or ROCm, starting from a CPU reference and progressively optimizing toward a GPU implementation with shared memory and eventually cuFFT or hipFFT.

## Dependencies

| Tool / Library | Version used |
|----------------|--------------|
| CUDA Toolkit   | 12.0         |
| ROCm           | 10.2.0       |
| g++            | 13.3.0       |
| GoogleTest     | 1.14.0       |

Only one GPU toolkit is needed: CUDA for NVIDIA GPUs, ROCm for AMD GPUs.

Install the CPU-side dependencies:

```bash
# Ubuntu/Debian
sudo apt install g++ libgtest-dev

# Arch
sudo pacman -S gcc gtest
```

On older Ubuntu/Debian releases, `libgtest-dev` ships only the sources. Build the libraries once with:

```bash
cd /usr/src/googletest
sudo cmake -DBUILD_SHARED_LIBS=ON .
sudo make
sudo make install
sudo ldconfig
```

CUDA Toolkit: <https://developer.nvidia.com/cuda/toolkit>
ROCm Toolkit: <https://rocm.docs.amd.com/en/latest/index.html>

## Project structure

```Markdown
cuda_fir/
├── include/
│   ├── fir.hpp           # Function declarations
│   └── gpu.hpp           # CUDA/HIP compatibility header
├── src/
│   ├── fir_cpu.cpp       # CPU reference implementation (complete)
│   ├── fir_naive.cu      # Naive GPU kernel (planned)
│   ├── fir_shared.cu     # Shared memory GPU kernel (planned)
│   └── main.cu           # Entry point (planned)
├── tests/
│   └── test_fir_cpu.cpp  # Google Test suite for CPU implementation
└── Makefile
```

## Build

```bash
make        # builds the CPU reference and the test suite
make test   # builds and runs the test suite
make app    # builds the GPU program (backend auto-detected)
make info   # shows the detected backend and GPU architecture
make clean  # removes build artifacts
```

The GPU backend is detected from the installed compiler (`hipcc` for ROCm, `nvcc` for CUDA). Override it if needed:

```bash
make app BACKEND=cuda GPU_ARCH=sm_86
make app BACKEND=rocm GPU_ARCH=gfx1100
```

## Implementation plan

| Stage | Implementation            | Status      |
|-------|---------------------------|-------------|
| 1     | CPU direct O(N·M)         | ✅ Complete |
| 2     | GPU naive kernel          | ✅ Complete |
| 3     | GPU shared memory         | 🔲 Planned  |
| 4     | cuFFT / hipFFT O(N log N) | 🔲 Planned  |

## Testing

The CPU implementation is validated with Google Test:

```bash
make test
```

```bash
[==========] Running 4 tests from 1 test suite.
[ RUN      ] fir_cpu.ImpulseResponse
[ RUN      ] fir_cpu.AllOnes
[ RUN      ] fir_cpu.ZeroInput
[ RUN      ] fir_cpu.SingleTap
[  PASSED  ] 4 tests.
```


The GPU implementation is validated with Google Test:

```bash
make test-gpu
```

```bash
[==========] Running 5 tests from 1 test suite.
[----------] Global test environment set-up.
[----------] 5 tests from fir_naive
[ RUN      ] fir_naive.ImpulseResponse
[       OK ] fir_naive.ImpulseResponse (182 ms)
[ RUN      ] fir_naive.AllOnes
[       OK ] fir_naive.AllOnes (0 ms)
[ RUN      ] fir_naive.ZeroInput
[       OK ] fir_naive.ZeroInput (0 ms)
[ RUN      ] fir_naive.SingleTap
[       OK ] fir_naive.SingleTap (0 ms)
[ RUN      ] fir_naive.MatchesCpu
[       OK ] fir_naive.MatchesCpu (216 ms)
[----------] 5 tests from fir_naive (399 ms total)

[----------] Global test environment tear-down
[==========] 5 tests from 1 test suite ran. (399 ms total)
[  PASSED  ] 5 tests.
```
