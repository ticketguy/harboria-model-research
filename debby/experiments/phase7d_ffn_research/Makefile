CC       := gcc
CXX      := g++
CFLAGS   := -std=c11 -O3 -march=native -fopenmp -fno-math-errno -Wall -Wextra -Werror -Iinclude
CXXFLAGS := -std=c++20 -O3 -march=native -fopenmp -fno-math-errno -Wall -Wextra -Werror -Iinclude -I../phase3_scale/include
LDFLAGS  := -fopenmp -lm

BUILD := build

.PHONY: all check clean

all: $(BUILD)/check_params_and_grad $(BUILD)/bench_stage0_ffn_ablation $(BUILD)/bench_stage1_ffn_shootout $(BUILD)/bench_stage1_passcode_c3b

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/p7d_ffn_kernels.o: src/p7d_ffn_kernels.c include/p7d_ffn.h | $(BUILD)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/p7d_block_engine.o: src/p7d_block_engine.c include/p7d_ffn.h | $(BUILD)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/p7d_ffn_kernels_fp64.o: src/p7d_ffn_kernels.c include/p7d_ffn.h | $(BUILD)
	$(CC) $(CFLAGS) -DP7D_USE_FP64 -c $< -o $@

$(BUILD)/p7d_block_engine_fp64.o: src/p7d_block_engine.c include/p7d_ffn.h | $(BUILD)
	$(CC) $(CFLAGS) -DP7D_USE_FP64 -c $< -o $@

$(BUILD)/check_params_and_grad: src/check_params_and_grad.cpp $(BUILD)/p7d_ffn_kernels_fp64.o $(BUILD)/p7d_block_engine_fp64.o | $(BUILD)
	$(CXX) $(CXXFLAGS) -DP7D_USE_FP64 $< $(BUILD)/p7d_ffn_kernels_fp64.o $(BUILD)/p7d_block_engine_fp64.o -o $@ $(LDFLAGS)

$(BUILD)/bench_stage0_ffn_ablation: src/bench_stage0_ffn_ablation.cpp $(BUILD)/p7d_ffn_kernels.o $(BUILD)/p7d_block_engine.o | $(BUILD)
	$(CXX) $(CXXFLAGS) $< $(BUILD)/p7d_ffn_kernels.o $(BUILD)/p7d_block_engine.o -o $@ $(LDFLAGS)

$(BUILD)/bench_stage1_ffn_shootout: src/bench_stage1_ffn_shootout.cpp $(BUILD)/p7d_ffn_kernels.o $(BUILD)/p7d_block_engine.o | $(BUILD)
	$(CXX) $(CXXFLAGS) $< $(BUILD)/p7d_ffn_kernels.o $(BUILD)/p7d_block_engine.o -o $@ $(LDFLAGS)

$(BUILD)/bench_stage1_passcode_c3b: src/bench_stage1_passcode_c3b.cpp $(BUILD)/p7d_ffn_kernels.o $(BUILD)/p7d_block_engine.o | $(BUILD)
	$(CXX) $(CXXFLAGS) $< $(BUILD)/p7d_ffn_kernels.o $(BUILD)/p7d_block_engine.o -o $@ $(LDFLAGS)

check: $(BUILD)/check_params_and_grad
	./$(BUILD)/check_params_and_grad

clean:
	rm -rf $(BUILD)
