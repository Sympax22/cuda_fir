# =======================================
# BACKEND SELECTION
# =======================================
# BACKEND is auto-detected from the installed GPU compiler (hipcc first,
# then nvcc). Override on the command line, e.g.:
#   make app BACKEND=cuda GPU_ARCH=sm_86
ifeq ($(origin BACKEND), undefined)
    ifneq ($(shell command -v hipcc 2>/dev/null),)
        BACKEND := rocm
    else ifneq ($(shell command -v nvcc 2>/dev/null),)
        BACKEND := cuda
    endif
endif

ifeq ($(BACKEND),rocm)
    GPUCC     := hipcc
    GPU_ARCH  ?= native
    GPU_FLAGS := -x hip --offload-arch=$(GPU_ARCH) -DUSE_HIP
else ifeq ($(BACKEND),cuda)
    GPUCC     := nvcc
    GPU_ARCH  ?= native
    GPU_FLAGS := -arch=$(GPU_ARCH) -DUSE_CUDA
else ifneq ($(BACKEND),)
    $(error Unknown BACKEND '$(BACKEND)'. Use rocm or cuda)
endif

# =======================================
# TOOLS AND FLAGS
# =======================================
CXX        := g++
CXXFLAGS   := -std=c++20 -O2 -Wall -Wextra
GPUCCFLAGS := -std=c++20 -O2
GTEST_LIBS := -lgtest -lgtest_main -lpthread

# =======================================
# PATHS
# =======================================
SRC_DIR   := src
INC_DIR   := include
TEST_DIR  := tests
BUILD_DIR := build
CPU_BUILD := $(BUILD_DIR)/cpu
GPU_SRC_DIR := $(SRC_DIR)/gpu
GPU_BUILD := $(BUILD_DIR)/$(BACKEND)

CPPFLAGS  := -I$(INC_DIR)

TARGET      := cuda_fir
TEST_TARGET := $(CPU_BUILD)/test_fir_cpu

CPU_SRCS  := $(SRC_DIR)/fir_cpu.cpp
GPU_SRCS  := $(GPU_SRC_DIR)/fir_naive.cu \
             $(GPU_SRC_DIR)/fir_shared.cu
MAIN_SRC  := $(GPU_SRC_DIR)/main.cu
TEST_SRCS := $(TEST_DIR)/test_fir_cpu.cpp

CPU_OBJS  := $(CPU_SRCS:$(SRC_DIR)/%.cpp=$(CPU_BUILD)/%.o)
GPU_OBJS  := $(GPU_SRCS:$(GPU_SRC_DIR)/%.cu=$(GPU_BUILD)/%.o)
MAIN_OBJ  := $(MAIN_SRC:$(GPU_SRC_DIR)/%.cu=$(GPU_BUILD)/%.o)
TEST_OBJS := $(TEST_SRCS:$(TEST_DIR)/%.cpp=$(CPU_BUILD)/%.o)

GPU_TEST_TARGET := $(GPU_BUILD)/test_fir_naive
GPU_TEST_OBJS   := $(CPU_BUILD)/test_fir_naive.o

# =======================================
# TARGETS
# =======================================
# Default: CPU reference + tests. The GPU program is built with `make app`
# (it needs a main() in src/main.cu first).
all: $(TEST_TARGET)

test: $(TEST_TARGET)
	./$(TEST_TARGET)

test-gpu: $(GPU_TEST_TARGET)
	    ./$(GPU_TEST_TARGET)

app: check-backend $(TARGET)

info:
	@echo "Backend:  $(if $(BACKEND),$(BACKEND),none found)"
	@echo "Compiler: $(GPUCC)"
	@echo "GPU arch: $(GPU_ARCH)"

check-backend:
ifeq ($(BACKEND),)
	$(error No GPU compiler found (hipcc or nvcc). Install ROCm or CUDA, or set BACKEND=rocm|cuda)
endif

# ---- link ----
$(TARGET): $(MAIN_OBJ) $(GPU_OBJS) $(CPU_OBJS)
	$(GPUCC) -o $@ $^

$(TEST_TARGET): $(TEST_OBJS) $(CPU_OBJS)
	$(CXX) $(CXXFLAGS) $^ -o $@ $(GTEST_LIBS)

$(GPU_TEST_TARGET): $(GPU_TEST_OBJS) $(GPU_OBJS) $(CPU_OBJS)
	$(GPUCC) $^ -o $@ $(GTEST_LIBS)   

# ---- compile ----
$(CPU_BUILD)/%.o: $(SRC_DIR)/%.cpp | $(CPU_BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -MMD -MP -c $< -o $@

$(CPU_BUILD)/%.o: $(TEST_DIR)/%.cpp | $(CPU_BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -MMD -MP -c $< -o $@

$(GPU_BUILD)/%.o: $(GPU_SRC_DIR)/%.cu | check-backend $(GPU_BUILD)
	$(GPUCC) $(CPPFLAGS) $(GPUCCFLAGS) $(GPU_FLAGS) -c $< -o $@

$(CPU_BUILD) $(GPU_BUILD):
	mkdir -p $@

# Rebuild objects when an included header changes
-include $(CPU_OBJS:.o=.d) $(TEST_OBJS:.o=.d) $(GPU_TEST_OBJS:.o=.d)

# =======================================
# CLEAN
# =======================================
clean:
	rm -rf $(BUILD_DIR) $(TARGET)

.PHONY: all test app info check-backend clean
