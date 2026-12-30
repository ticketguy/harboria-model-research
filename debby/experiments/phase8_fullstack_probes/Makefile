CC       := gcc
CXX      := g++
P7D      := ../phase7d_ffn_research
P3       := ../phase3_scale

CFLAGS_FP32   := -std=c11 -O3 -march=native -fopenmp -fno-math-errno -Wall -Wextra -Werror -Iinclude -I$(P7D)/include
CFLAGS_FP64   := -std=c11 -O3 -march=native -fopenmp -fno-math-errno -Wall -Wextra -Werror -DP7D_USE_FP64 -Iinclude -I$(P7D)/include
CXXFLAGS_FP32 := -std=c++20 -O3 -march=native -fopenmp -fno-math-errno -Wall -Wextra -Werror -Iinclude -I$(P7D)/include -I$(P3)/include
CXXFLAGS_FP64 := -std=c++20 -O3 -march=native -fopenmp -fno-math-errno -Wall -Wextra -Werror -DP7D_USE_FP64 -Iinclude -I$(P7D)/include -I$(P3)/include
LDFLAGS       := -fopenmp -lm

BUILD := build

.PHONY: all clean gradcheck

all: $(BUILD)/gradcheck_p8a_fp64 $(BUILD)/bench_p8a_probes $(BUILD)/bench_p8a_chunk_wy

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/p7d_ffn_fp64.o: $(P7D)/src/p7d_ffn_kernels.c $(P7D)/include/p7d_ffn.h | $(BUILD)
	$(CC) $(CFLAGS_FP64) -c $< -o $@

$(BUILD)/p8a_engine_fp64.o: src/p8a_probes_engine.c include/p8a_probes.h $(P7D)/include/p7d_ffn.h | $(BUILD)
	$(CC) $(CFLAGS_FP64) -c $< -o $@

$(BUILD)/p7d_ffn.o: $(P7D)/src/p7d_ffn_kernels.c $(P7D)/include/p7d_ffn.h | $(BUILD)
	$(CC) $(CFLAGS_FP32) -c $< -o $@

$(BUILD)/p8a_engine.o: src/p8a_probes_engine.c include/p8a_probes.h $(P7D)/include/p7d_ffn.h | $(BUILD)
	$(CC) $(CFLAGS_FP32) -c $< -o $@

$(BUILD)/gradcheck_p8a_fp64: src/gradcheck_p8a_fp64.cpp $(BUILD)/p8a_engine_fp64.o $(BUILD)/p7d_ffn_fp64.o | $(BUILD)
	$(CXX) $(CXXFLAGS_FP64) $< $(BUILD)/p8a_engine_fp64.o $(BUILD)/p7d_ffn_fp64.o -o $@ $(LDFLAGS)

$(BUILD)/bench_p8a_probes: src/bench_p8a_probes.cpp $(BUILD)/p8a_engine.o $(BUILD)/p7d_ffn.o | $(BUILD)
	$(CXX) $(CXXFLAGS_FP32) $< $(BUILD)/p8a_engine.o $(BUILD)/p7d_ffn.o -o $@ $(LDFLAGS)

$(BUILD)/bench_p8a_chunk_wy: src/bench_p8a_chunk_wy.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS_FP32) $< -o $@ $(LDFLAGS)

gradcheck: $(BUILD)/gradcheck_p8a_fp64
	./$(BUILD)/gradcheck_p8a_fp64

clean:
	rm -rf $(BUILD)
