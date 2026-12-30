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

all: $(BUILD)/gradcheck_p8b_fp64 $(BUILD)/bench_p8b_books $(BUILD)/bench_p8b_memory_c4b $(BUILD)/bench_p8b_s5_h4 $(BUILD)/bench_p8b_latency

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/p7d_ffn_fp64.o: $(P7D)/src/p7d_ffn_kernels.c $(P7D)/include/p7d_ffn.h | $(BUILD)
	$(CC) $(CFLAGS_FP64) -c $< -o $@

$(BUILD)/p8b_engine_fp64.o: src/p8b_engine.c include/p8b_blocks.h $(P7D)/include/p7d_ffn.h | $(BUILD)
	$(CC) $(CFLAGS_FP64) -c $< -o $@

$(BUILD)/p7d_ffn.o: $(P7D)/src/p7d_ffn_kernels.c $(P7D)/include/p7d_ffn.h | $(BUILD)
	$(CC) $(CFLAGS_FP32) -c $< -o $@

$(BUILD)/p8b_engine.o: src/p8b_engine.c include/p8b_blocks.h $(P7D)/include/p7d_ffn.h | $(BUILD)
	$(CC) $(CFLAGS_FP32) -c $< -o $@

$(BUILD)/gradcheck_p8b_fp64: src/gradcheck_p8b_fp64.cpp $(BUILD)/p8b_engine_fp64.o $(BUILD)/p7d_ffn_fp64.o | $(BUILD)
	$(CXX) $(CXXFLAGS_FP64) $< $(BUILD)/p8b_engine_fp64.o $(BUILD)/p7d_ffn_fp64.o -o $@ $(LDFLAGS)

$(BUILD)/bench_p8b_books: src/bench_p8b_books.cpp $(BUILD)/p8b_engine.o $(BUILD)/p7d_ffn.o | $(BUILD)
	$(CXX) $(CXXFLAGS_FP32) $< $(BUILD)/p8b_engine.o $(BUILD)/p7d_ffn.o -o $@ $(LDFLAGS)

$(BUILD)/bench_p8b_memory_c4b: src/bench_p8b_memory_c4b.cpp $(BUILD)/p8b_engine.o $(BUILD)/p7d_ffn.o | $(BUILD)
	$(CXX) $(CXXFLAGS_FP32) $< $(BUILD)/p8b_engine.o $(BUILD)/p7d_ffn.o -o $@ $(LDFLAGS)

$(BUILD)/bench_p8b_s5_h4: src/bench_p8b_s5_h4.cpp $(BUILD)/p8b_engine.o $(BUILD)/p7d_ffn.o | $(BUILD)
	$(CXX) $(CXXFLAGS_FP32) $< $(BUILD)/p8b_engine.o $(BUILD)/p7d_ffn.o -o $@ $(LDFLAGS)

$(BUILD)/bench_p8b_latency: src/bench_p8b_latency.cpp $(BUILD)/p8b_engine.o $(BUILD)/p7d_ffn.o | $(BUILD)
	$(CXX) $(CXXFLAGS_FP32) $< $(BUILD)/p8b_engine.o $(BUILD)/p7d_ffn.o -o $@ $(LDFLAGS)

gradcheck: $(BUILD)/gradcheck_p8b_fp64
	./$(BUILD)/gradcheck_p8b_fp64

clean:
	rm -rf $(BUILD)
