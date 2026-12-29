CC       := gcc
CXX      := g++
P5       := ../phase5_capacity
P3       := ../phase3_scale
CFLAGS   := -std=c11 -O3 -march=native -fopenmp -fno-math-errno -Wall -Wextra -Werror -I$(P5)/include
CXXFLAGS := -std=c++20 -O3 -march=native -fopenmp -fno-math-errno -Wall -Wextra -Werror -Iinclude -I$(P5)/include -I$(P3)/include
LDFLAGS  := -fopenmp -lm
BUILD    := build

.PHONY: all clean

all: $(BUILD)/train_cap $(BUILD)/eval_cap $(BUILD)/probe_cap

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/p5_engine.o: $(P5)/src/p5_engine.c $(P5)/include/p5_engine.h | $(BUILD)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/train_cap: src/train_cap.cpp $(BUILD)/p5_engine.o include/cap_common.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< $(BUILD)/p5_engine.o -o $@ $(LDFLAGS)

$(BUILD)/eval_cap: src/eval_cap.cpp $(BUILD)/p5_engine.o include/cap_common.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< $(BUILD)/p5_engine.o -o $@ $(LDFLAGS)

$(BUILD)/probe_cap: src/probe_cap.cpp $(BUILD)/p5_engine.o include/cap_common.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< $(BUILD)/p5_engine.o -o $@ $(LDFLAGS)

clean:
	rm -rf $(BUILD)
