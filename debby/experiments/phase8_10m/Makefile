CC       := gcc
CXX      := g++
P5       := ../phase5_capacity
CFLAGS   := -std=c11 -O3 -march=native -fopenmp -fno-math-errno -Wall -Wextra -Werror -I$(P5)/include
CXXFLAGS := -std=c++20 -O3 -march=native -fopenmp -fno-math-errno -Wall -Wextra -Werror -I$(P5)/include -I../phase3_scale/include
LDFLAGS  := -fopenmp -lm
BUILD    := build

.PHONY: all clean
all: $(BUILD)/time_10m $(BUILD)/encode_corpus

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/p5_engine.o: $(P5)/src/p5_engine.c $(P5)/include/p5_engine.h | $(BUILD)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/time_10m: src/time_10m.cpp $(BUILD)/p5_engine.o | $(BUILD)
	$(CXX) $(CXXFLAGS) $< $(BUILD)/p5_engine.o -o $@ $(LDFLAGS)

$(BUILD)/encode_corpus: src/encode_corpus.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

clean:
	rm -rf $(BUILD)
