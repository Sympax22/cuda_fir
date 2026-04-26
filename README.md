# cuda_fir

Interview training project — implementing a FIR filter in CUDA, starting from a
CPU reference and progressively optimizing toward a GPU implementation with shared
memory and eventually cuFFT.

## Dependencies

| Tool / Library | Version used |
|----------------|--------------|
| CUDA Toolkit   | 12.0         |
| gcc            | 13.3.0       |
| g++            | 13.3.0       |
| libgtest-dev   | 1.14.0       |

Install on Ubuntu/Debian:

```bash
sudo apt install gcc g++ libgtest-dev
```

CUDA Toolkit: https://developer.nvidia.com/cuda-downloads

After installing libgtest-dev, build the libraries manually:

```bash
cd /usr/src/googletest
sudo cmake -DBUILD_SHARED_LIBS=ON .
sudo make
sudo make install
sudo ldconfig
```

## Project structure

```
cuda_fir/
├── include/
│   └── fir.h           # Function declarations
├── src/
│   ├── fir_cpu.c       # CPU reference implementation (complete)
│   ├── fir_naive.cu    # Naive GPU kernel (in progress)
│   ├── fir_shared.cu   # Shared memory GPU kernel (planned)
│   └── main.cu         # Entry point (planned)
├── tests/
│   └── test_fir_cpu.cpp  # Google Test suite for CPU implementation
├── logs/
└── Makefile
```

## Build

```bash
make        # builds the main binary
make test   # builds and runs the test suite
make clean  # removes build artifacts
```

## Implementation plan

| Stage | Implementation       | Status      |
|-------|----------------------|-------------|
| 1     | CPU direct O(N·M)    | ✅ Complete  |
| 2     | GPU naive kernel     | 🔲 Planned  |
| 3     | GPU shared memory    | 🔲 Planned  |
| 4     | cuFFT O(N log N)     | 🔲 Planned  |

## Testing

The CPU implementation is validated with Google Test:

```bash
make test
```

```
[==========] Running 4 tests from 1 test suite.
[ RUN      ] fir_cpu.ImpulseResponse
[ RUN      ] fir_cpu.AllOnes
[ RUN      ] fir_cpu.ZeroInput
[ RUN      ] fir_cpu.SingleTap
[  PASSED  ] 4 tests.
```