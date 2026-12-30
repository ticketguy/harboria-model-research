CC       := gcc
CXX      := g++
P7D      := ../phase7d_ffn_research
P8B      := ../phase8_khl_native_blocks
P3       := ../phase3_scale

CFLAGS_FP32   := -std=c11 -O3 -march=native -fopenmp -fno-math-errno -Wall -Wextra -Werror -I$(P8B)/include -I$(P7D)/include
CXXFLAGS_FP32 := -std=c++20 -O3 -march=native -fopenmp -fno-math-errno -Wall -Wextra -Werror -I$(P8B)/include -I$(P7D)/include -I$(P3)/include
LDFLAGS       := -fopenmp -lm

BUILD := build

.PHONY: all clean

all: $(BUILD)/encode_cl_domains $(BUILD)/bench_cl1_books $(BUILD)/bench_cl2_skills

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/encode_cl_domains: src/encode_cl_domains.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS_FP32) $< -o $@

$(BUILD)/p7d_ffn.o: $(P7D)/src/p7d_ffn_kernels.c $(P7D)/include/p7d_ffn.h | $(BUILD)
	$(CC) $(CFLAGS_FP32) -c $< -o $@

$(BUILD)/p8b_engine.o: $(P8B)/src/p8b_engine.c $(P8B)/include/p8b_blocks.h $(P7D)/include/p7d_ffn.h | $(BUILD)
	$(CC) $(CFLAGS_FP32) -c $< -o $@

$(BUILD)/bench_cl1_books: src/bench_cl1_books.cpp $(BUILD)/p8b_engine.o $(BUILD)/p7d_ffn.o | $(BUILD)
	$(CXX) $(CXXFLAGS_FP32) $< $(BUILD)/p8b_engine.o $(BUILD)/p7d_ffn.o -o $@ $(LDFLAGS)

$(BUILD)/bench_cl2_skills: src/bench_cl2_skills.cpp $(BUILD)/p8b_engine.o $(BUILD)/p7d_ffn.o | $(BUILD)
	$(CXX) $(CXXFLAGS_FP32) $< $(BUILD)/p8b_engine.o $(BUILD)/p7d_ffn.o -o $@ $(LDFLAGS)

clean:
	rm -rf $(BUILD)
