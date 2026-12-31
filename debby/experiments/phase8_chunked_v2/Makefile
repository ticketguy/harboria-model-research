CC       := gcc
CXX      := g++
P7D_DIR  := ../phase7d_ffn_research
P3_INC   := ../phase3_scale/include

CFLAGS     := -std=c11 -O3 -march=native -fopenmp -fno-math-errno -Wall -Wextra -Werror -Iinclude -I$(P7D_DIR)/include
CXXFLAGS   := -std=c++20 -O3 -march=native -fopenmp -fno-math-errno -Wall -Wextra -Werror -Iinclude -I$(P7D_DIR)/include -I$(P3_INC)
CFLAGS64   := $(CFLAGS) -DP7D_USE_FP64
CXXFLAGS64 := $(CXXFLAGS) -DP7D_USE_FP64
LDFLAGS    := -fopenmp -lm

BUILD := build

.PHONY: all clean

all: $(BUILD)/gradcheck_p8v2_fp64 $(BUILD)/bench_v2_books $(BUILD)/bench_v2_passcode $(BUILD)/bench_v2_s5

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/p7d_ffn_kernels.o: $(P7D_DIR)/src/p7d_ffn_kernels.c $(P7D_DIR)/include/p7d_ffn.h | $(BUILD)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/p8v2_ffn.o: src/p8v2_ffn.c include/p8v2.h $(P7D_DIR)/include/p7d_ffn.h | $(BUILD)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/p8v2_engine.o: src/p8v2_engine.c include/p8v2.h $(P7D_DIR)/include/p7d_ffn.h | $(BUILD)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/p7d_ffn_kernels_fp64.o: $(P7D_DIR)/src/p7d_ffn_kernels.c $(P7D_DIR)/include/p7d_ffn.h | $(BUILD)
	$(CC) $(CFLAGS64) -c $< -o $@

$(BUILD)/p8v2_ffn_fp64.o: src/p8v2_ffn.c include/p8v2.h $(P7D_DIR)/include/p7d_ffn.h | $(BUILD)
	$(CC) $(CFLAGS64) -c $< -o $@

$(BUILD)/p8v2_engine_fp64.o: src/p8v2_engine.c include/p8v2.h $(P7D_DIR)/include/p7d_ffn.h | $(BUILD)
	$(CC) $(CFLAGS64) -c $< -o $@

$(BUILD)/gradcheck_p8v2_fp64: src/gradcheck_p8v2_fp64.cpp $(BUILD)/p7d_ffn_kernels_fp64.o $(BUILD)/p8v2_ffn_fp64.o $(BUILD)/p8v2_engine_fp64.o | $(BUILD)
	$(CXX) $(CXXFLAGS64) $^ -o $@ $(LDFLAGS)

$(BUILD)/bench_v2_books: src/bench_v2_books.cpp $(BUILD)/p7d_ffn_kernels.o $(BUILD)/p8v2_ffn.o $(BUILD)/p8v2_engine.o | $(BUILD)
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)

$(BUILD)/bench_v2_passcode: src/bench_v2_passcode.cpp $(BUILD)/p7d_ffn_kernels.o $(BUILD)/p8v2_ffn.o $(BUILD)/p8v2_engine.o | $(BUILD)
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)

$(BUILD)/bench_v2_s5: src/bench_v2_s5.cpp $(BUILD)/p7d_ffn_kernels.o $(BUILD)/p8v2_ffn.o $(BUILD)/p8v2_engine.o | $(BUILD)
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)

clean:
	rm -rf $(BUILD)
