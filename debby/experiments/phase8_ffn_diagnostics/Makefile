CC       := gcc
CXX      := g++
P7D_DIR  := ../phase7d_ffn_research
P3_INC   := ../phase3_scale/include

CFLAGS   := -std=c11 -O3 -march=native -fopenmp -fno-math-errno -Wall -Wextra -Werror -I$(P7D_DIR)/include
CXXFLAGS := -std=c++20 -O3 -march=native -fopenmp -fno-math-errno -Wall -Wextra -Werror -I$(P7D_DIR)/include -I$(P3_INC)
LDFLAGS  := -fopenmp -lm

BUILD    := build

.PHONY: all clean

all: $(BUILD)/bench_ffn_diagnostics

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/p7d_ffn_kernels.o: $(P7D_DIR)/src/p7d_ffn_kernels.c $(P7D_DIR)/include/p7d_ffn.h | $(BUILD)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/p7d_block_engine.o: $(P7D_DIR)/src/p7d_block_engine.c $(P7D_DIR)/include/p7d_ffn.h | $(BUILD)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/bench_ffn_diagnostics: src/bench_ffn_diagnostics.cpp $(BUILD)/p7d_ffn_kernels.o $(BUILD)/p7d_block_engine.o | $(BUILD)
	$(CXX) $(CXXFLAGS) $< $(BUILD)/p7d_ffn_kernels.o $(BUILD)/p7d_block_engine.o -o $@ $(LDFLAGS)

clean:
	rm -rf $(BUILD)
