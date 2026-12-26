CC       := gcc
CXX      := g++
CFLAGS   := -std=c11 -O3 -march=native -fopenmp -fno-math-errno -Wall -Wextra -Werror -Iinclude
CXXFLAGS := -std=c++20 -O3 -march=native -fopenmp -fno-math-errno -Wall -Wextra -Werror -Iinclude -I../phase3_scale/include
LDFLAGS  := -fopenmp -lm

BUILD := build

.PHONY: all test clean

all: $(BUILD)/gradcheck_p5_fp64 $(BUILD)/bench_p5_needle $(BUILD)/bench_p5_books

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/p5_engine.o: src/p5_engine.c include/p5_engine.h | $(BUILD)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/p5_engine_fp64.o: src/p5_engine.c include/p5_engine.h | $(BUILD)
	$(CC) $(CFLAGS) -DP5_USE_FP64 -c $< -o $@

$(BUILD)/gradcheck_p5_fp64: src/gradcheck_p5_fp64.cpp $(BUILD)/p5_engine_fp64.o | $(BUILD)
	$(CXX) $(CXXFLAGS) -DP5_USE_FP64 $< $(BUILD)/p5_engine_fp64.o -o $@ $(LDFLAGS)

$(BUILD)/bench_p5_needle: src/bench_p5_needle.cpp $(BUILD)/p5_engine.o | $(BUILD)
	$(CXX) $(CXXFLAGS) $< $(BUILD)/p5_engine.o -o $@ $(LDFLAGS)

$(BUILD)/bench_p5_books: src/bench_p5_books.cpp $(BUILD)/p5_engine.o | $(BUILD)
	$(CXX) $(CXXFLAGS) $< $(BUILD)/p5_engine.o -o $@ $(LDFLAGS)

test: $(BUILD)/gradcheck_p5_fp64
	./$(BUILD)/gradcheck_p5_fp64

clean:
	rm -rf $(BUILD)
