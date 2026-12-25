CC      := gcc
CXX     := g++
CFLAGS  := -std=c11 -O3 -march=native -Wall -Wextra -Werror=implicit-function-declaration -Iinclude
CXXFLAGS:= -std=c++20 -O3 -march=native -Wall -Wextra -Iinclude
LDFLAGS := -lm -lpthread

BUILD_DIR := build

C_SRCS := src/math_kernels.c src/model.c
C_OBJS := $(BUILD_DIR)/math_kernels.o $(BUILD_DIR)/model.o

.PHONY: all clean test bench bench2 audit

all: $(BUILD_DIR)/gradcheck $(BUILD_DIR)/bench_head2head $(BUILD_DIR)/bench_phase2 $(BUILD_DIR)/bench_audit

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/%.o: src/%.c include/math_kernels.h include/model.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/gradcheck: src/gradcheck.cpp $(C_OBJS) include/math_kernels.h include/model.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) src/gradcheck.cpp $(C_OBJS) -o $@ $(LDFLAGS)

$(BUILD_DIR)/bench_head2head: src/runner.cpp src/benchmarks.hpp $(C_OBJS) include/math_kernels.h include/model.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) src/runner.cpp $(C_OBJS) -o $@ $(LDFLAGS)

$(BUILD_DIR)/bench_phase2: src/runner_phase2.cpp src/benchmarks.hpp $(C_OBJS) include/math_kernels.h include/model.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) src/runner_phase2.cpp $(C_OBJS) -o $@ $(LDFLAGS)

$(BUILD_DIR)/bench_audit: src/runner_audit_khlv2.cpp src/benchmarks.hpp $(C_OBJS) include/math_kernels.h include/model.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) src/runner_audit_khlv2.cpp $(C_OBJS) -o $@ $(LDFLAGS)

test: $(BUILD_DIR)/gradcheck
	./$(BUILD_DIR)/gradcheck

bench: $(BUILD_DIR)/bench_head2head
	./$(BUILD_DIR)/bench_head2head

bench2: $(BUILD_DIR)/bench_phase2
	./$(BUILD_DIR)/bench_phase2

audit: $(BUILD_DIR)/bench_audit
	./$(BUILD_DIR)/bench_audit

clean:
	rm -rf $(BUILD_DIR)
