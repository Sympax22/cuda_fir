# cuda_fir

Interview training project: implementing a FIR filter in CUDA or ROCm, starting from a CPU reference and progressively optimizing toward a GPU implementation with shared memory and eventually cuFFT or hipFFT.

## Dependencies

| Tool / Library | Minimum         | Tested with | Why the minimum                                            |
|----------------|-----------------|-------------|------------------------------------------------------------|
| g++            | 10              | 13.3.0      | `-std=c++20`                                               |
| GNU Make       | 3.81            |             | `else ifeq` in the Makefile                                |
| GoogleTest     | 1.10            | 1.14.0      | only basic `TEST` / `EXPECT_*` macros are used             |
| CUDA Toolkit   | 12.0            | 12.0        | `nvcc -std=c++20` (12.0+); `-arch=native` (11.6+)          |
| ROCm           | 6.x (untested)  | 10.2.0      | only basic HIP runtime calls; `--offload-arch=native`      |

Only one GPU toolkit is needed: CUDA for NVIDIA GPUs, ROCm for AMD GPUs.

Notes:

* **CUDA and host compiler:** each CUDA release only accepts a limited range of
  GCC versions as host compiler. If `nvcc` fails with `unsupported GNU version`,
  either install a CUDA release that supports your GCC or point `nvcc` to an
  older GCC with `-ccbin`.
* **NVIDIA driver:** must be new enough for the installed CUDA release. Under WSL2,
  the driver is the Windows NVIDIA driver; do not install a Linux driver inside WSL.
* **ROCm:** only 10.2.0 has been tested. Older releases are expected to work since
  the code uses only `hipMalloc`, `hipMemcpy` and kernel launches, but this is not verified.
  Check that your GPU is on the ROCm support list for your release.
* **GPU architecture:** `GPU_ARCH` defaults to `native` (detects the installed GPU).
  If detection fails, set it explicitly, e.g. `GPU_ARCH=sm_86` (RTX 30xx) or
  `GPU_ARCH=gfx1101` (RX 7800 XT).

Install the CPU-side dependencies:

```bash
# Ubuntu/Debian
sudo apt install g++ libgtest-dev
```

```bash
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

* CUDA Toolkit: <https://developer.nvidia.com/cuda/toolkit>
* ROCm Toolkit: <https://rocm.docs.amd.com/en/latest/index.html>

## Project structure

```Markdown
cuda_fir/
├── include/
│   ├── fir.hpp             # Function declarations
│   ├── gpu.hpp             # CUDA/HIP compatibility header
│   └── random.hpp          # Random test signal helpers
├── src/
│   ├── fir_cpu.cpp         # CPU reference implementation (complete)
│   └── gpu/
│       ├── fir_naive.cu    # Naive GPU kernel (complete)
│       ├── fir_shared.cu   # Shared memory GPU kernel (planned)
│       └── main.cu         # Entry point (planned)
├── tests/
│   ├── test_fir_cpu.cpp    # Google Test suite for the CPU implementation
│   └── test_fir_naive.cpp  # Google Test suite for the naive GPU kernel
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

## Roadmap

Goal: a FIR filter that runs on CPU, NVIDIA (CUDA) and AMD (HIP/ROCm), first on
whole arrays, then on a continuous stream of samples, with the program deciding
per block whether the GPU is worth the transfer cost.

Filter definition used throughout (zero padding, output length N):

```text
y[n] = sum_{k=0}^{M-1} h[k] * x[n-k],   x[n] = 0 for n < 0
```

Every stage is validated against `fir_cpu` with GoogleTest before moving on.

| Stage | Topic                                   | Status      |
|-------|-----------------------------------------|-------------|
| 1     | CPU reference O(N·M)                    | ✅ Complete |
| 2     | GPU naive kernel (CUDA + HIP)           | ✅ Complete |
| 3     | GPU shared memory kernel                | 🔲 Next     |
| 4     | Benchmark harness and `main` CLI        | 🔲 Planned  |
| 5     | FFT-based filtering (cuFFT / hipFFT)    | 🔲 Planned  |
| 6     | Streaming: blocks, buffers, threads     | 🔲 Planned  |
| 7     | GPU streams: overlap transfer + compute | 🔲 Planned  |
| 8     | CPU / GPU dispatch by load              | 🔲 Planned  |

### Stage 1: CPU reference ✅

- `fir_cpu` in `src/fir_cpu.cpp`, direct O(N·M) loop.
- Tests: `ImpulseResponse`, `AllOnes`, `ZeroInput`, `SingleTap`.

### Stage 2: GPU naive kernel ✅

- `fir_naive`: one thread per output sample, global memory only.
- Shared CUDA/HIP layer in `include/gpu.hpp` (API macros, `GPU_CHECK`).
- Makefile detects the backend (`hipcc` / `nvcc`), separate build dirs, `test-gpu` target.
- Tested on RX 7800 XT (ROCm) and RTX 3080 (CUDA, WSL2), including the 1M-sample `MatchesCpu` cases.

Open items:

- [ ] Run `compute-sanitizer --tool memcheck` on the CUDA build with 0 errors.
- [ ] Check that the WSL fixes (`<cstdio>` in `gpu.hpp`, `-lpthread`, `GPU_ARCH ?= native`) are on `main`.

### Stage 3: GPU shared memory kernel

- `fir_shared`: each block loads its input tile plus the M-1 preceding samples
  (the halo) into shared memory once, then every thread reads from shared memory.
- Coefficients in constant memory (or shared memory if M is too large for constant memory).
- Handle M larger than what fits in shared memory (fall back, or tile over k).

Done when:

- [ ] Same test suite as `fir_naive` passes on both backends.
- [ ] Measured speedup over `fir_naive` for a few (N, M) pairs.

### Stage 4: Benchmark harness and CLI

Needed before the later stages, since they are all about measured tradeoffs.

- `main.cu` with a CLI, for example:

  ```bash
  ./cuda_fir --N 1000000 --M 64 --mode all
  ./cuda_fir --input signal.bin --filter coeffs.bin --output out.bin --mode gpu_shared
  ```

- Timing per mode with GPU events (kernel only) and wall clock (including transfers).
- Report host-to-device, kernel, and device-to-host time separately.
- Output a CSV so results can be plotted over N and M.

Done when:

- [ ] A table or plot of CPU vs naive vs shared over a range of N and M, on both GPUs.

### Stage 5: FFT-based filtering

- Convolution via FFT: O(N log N) instead of O(N·M), worth it for large M.
- Use cuFFT / hipFFT behind a small wrapper in `gpu.hpp` (or a separate header).
- For long or unbounded signals use block convolution (overlap-save or overlap-add);
  this is also the basis for the streaming stage.

Done when:

- [ ] Results match `fir_cpu` within a float tolerance chosen and justified for FFT round-off.
- [ ] Benchmark shows the M at which FFT beats direct convolution.

### Stage 6: Streaming

Treat the input as a live source instead of a whole array.

- Source: read a file in fixed-size blocks at a configurable rate (simulates an SDR or sensor).
- Filter state: each block needs the last M-1 input samples of the previous block,
  so the output is identical to filtering the whole signal at once.
- Threads: reader -> processing -> writer, connected by bounded queues
  (single-producer single-consumer ring buffers).
- Overflow policy: decide what happens when processing falls behind
  (block, or drop and count overruns), and report it.
- No allocation in the hot path; buffers are allocated once up front.

Done when:

- [ ] Streamed output is bit-identical to (CPU) or within tolerance of (GPU) the whole-array result.
- [ ] Throughput, latency per block, and overrun count are reported.

### Stage 7: GPU streams

- Pinned host memory for the transfer buffers.
- Several CUDA/HIP streams so the upload of block i+1, the kernel for block i, and
  the download of block i-1 run at the same time (double or triple buffering).
- Compare against the single-stream version from stage 6.

Done when:

- [ ] Timeline (Nsight Systems / rocprof) shows the overlap.
- [ ] Measured throughput gain over stage 6.

### Stage 8: CPU / GPU dispatch by load

Decide per block (or per stream configuration) where to run the filter.

- Cost model from the stage 4 measurements:
  - CPU time grows with N·M.
  - GPU time = fixed launch overhead + transfer time (proportional to N) + kernel time.
- Calibrate the model at startup with a short benchmark on the actual machine,
  instead of hardcoding thresholds.
- Optionally take current load into account (queue fill level, GPU busy).
- Log which device was chosen for each block and why.

Done when:

- [ ] Dispatch picks the faster device in a sweep over N and M, checked against measured times.
- [ ] Results stay correct when consecutive blocks run on different devices (filter state is handed over).

### Later / optional

- Complex-valued input (I/Q samples), as from an SDR.
- Multi-channel input.
- CMake build next to the Makefile.
- CI that builds and runs the CPU tests.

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
[       OK ] fir_naive.ImpulseResponse
[ RUN      ] fir_naive.AllOnes
[       OK ] fir_naive.AllOnes
[ RUN      ] fir_naive.ZeroInput
[       OK ] fir_naive.ZeroInput
[ RUN      ] fir_naive.SingleTap
[       OK ] fir_naive.SingleTap
[ RUN      ] fir_naive.MatchesCpu
[       OK ] fir_naive.MatchesCpu
[----------] 5 tests from fir_naive

[----------] Global test environment tear-down
[==========] 5 tests from 1 test suite ran.
[  PASSED  ] 5 tests.
```
