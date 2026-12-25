CC       := gcc
CXX      := g++
CFLAGS   := -std=c11 -O3 -march=native -fopenmp -fno-math-errno -Wall -Wextra -Werror=implicit-function-declaration -Iinclude
CXXFLAGS := -std=c++20 -O3 -march=native -fopenmp -Wall -Wextra -Iinclude
LDFLAGS  := -lm -fopenmp

BUILD := build

.PHONY: all clean test scale needle

all: $(BUILD)/bpe_tokenizer $(BUILD)/gradcheck_p3 $(BUILD)/bench_phase3 $(BUILD)/bench_needle

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/phase3_engine.o: src/phase3_engine.c include/phase3_engine.h | $(BUILD)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/bpe_tokenizer: src/bpe_tokenizer.cpp include/bpe_codec.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

$(BUILD)/gradcheck_p3: src/gradcheck_p3.cpp $(BUILD)/phase3_engine.o include/phase3_engine.h | $(BUILD)
	$(CXX) $(CXXFLAGS) src/gradcheck_p3.cpp $(BUILD)/phase3_engine.o -o $@ $(LDFLAGS)

$(BUILD)/bench_phase3: src/bench_phase3.cpp $(BUILD)/phase3_engine.o include/phase3_engine.h include/bpe_codec.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) src/bench_phase3.cpp $(BUILD)/phase3_engine.o -o $@ $(LDFLAGS)

$(BUILD)/bench_needle: src/bench_needle.cpp $(BUILD)/phase3_engine.o include/phase3_engine.h include/bpe_codec.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) src/bench_needle.cpp $(BUILD)/phase3_engine.o -o $@ $(LDFLAGS)

test: $(BUILD)/gradcheck_p3
	./$(BUILD)/gradcheck_p3

scale: $(BUILD)/bench_phase3
	./$(BUILD)/bench_phase3

needle: $(BUILD)/bench_needle
	./$(BUILD)/bench_needle

clean:
	rm -rf $(BUILD)
