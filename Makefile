# =======================================
# INITIALIZATION
# =======================================
NVCC = nvcc
CC   = gcc
CXX  = g++

NVCC_FLAGS  = -arch=sm_50 -O2
CC_FLAGS    = -O2 -Wall
CXX_FLAGS   = -O2 -Wall
GTEST_FLAGS = -lgtest -lgtest_main -lpthread
GTEST_FLAGS = -lgtest -lgtest_main -lpthread

SRC_DIR   = src
INC_DIR   = include
BUILD_DIR = build
TEST_DIR  = tests

TARGET      = cuda_fir
TEST_TARGET = $(BUILD_DIR)/test_fir_cpu

CUDA_SRCS = $(SRC_DIR)/main.cu \
	    $(SRC_DIR)/fir_naive.cu \
	    $(SRC_DIR)/fir_shared.cu

C_SRCS    = $(SRC_DIR)/fir_cpu.c
TEST_SRCS = $(TEST_DIR)/test_fir_cpu.cpp $(SRC_DIR)/fir_cpu.c

CUDA_OBJS = $(CUDA_SRCS:$(SRC_DIR)/%.cu=$(BUILD_DIR)/%.o)
C_OBJS    = $(C_SRCS:$(SRC_DIR)/%.c=$(BUILD_DIR)/%.o)
ALL_OBJS  = $(CUDA_OBJS) $(C_OBJS)

# =======================================
# EXECUTION
# =======================================
all: $(BUILD_DIR) $(TARGET)

$(TARGET): $(ALL_OBJS)
	$(NVCC) $(NVCC_FLAGS) -o $@ $^

$(BUILD_DIR)/%.o: $(SRC_DIR)/%.cu | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -I$(INC_DIR) -c $< -o $@

$(BUILD_DIR)/%.o: $(SRC_DIR)/%.c | $(BUILD_DIR)
	$(CC) $(CC_FLAGS) -I$(INC_DIR) -c $< -o $@

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

test: $(BUILD_DIR) $(TEST_TARGET)
	./$(TEST_TARGET)

$(TEST_TARGET): $(TEST_SRCS) | $(BUILD_DIR)
	$(CXX) $(CXX_FLAGS) -I$(INC_DIR) $^ -o $@ $(GTEST_FLAGS)

# =======================================
# CLEAN
# =======================================
clean:
	rm -rf $(BUILD_DIR) $(TARGET)

.PHONY: all clean test