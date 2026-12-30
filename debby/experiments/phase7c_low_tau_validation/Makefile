CC       := gcc
CXX      := g++
P7B      := ../phase7b_capacity_study
P5       := ../phase5_capacity
P3       := ../phase3_scale
CR       := ../cleanroom_lab

CFLAGS_P5   := -std=c11 -O3 -march=native -fopenmp -fno-math-errno -Wall -Wextra -Werror -I$(P5)/include
CXXFLAGS_P5 := -std=c++20 -O3 -march=native -fopenmp -fno-math-errno -Wall -Wextra -Werror -I$(P7B)/include -I$(P5)/include -I$(P3)/include
LDFLAGS_P5  := -fopenmp -lm

CFLAGS_CR   := -std=c11 -O3 -march=native -Wall -Wextra -Werror=implicit-function-declaration -I$(CR)/include
CXXFLAGS_CR := -std=c++20 -O3 -march=native -Wall -Wextra -I$(CR)/include -I$(CR)/src
LDFLAGS_CR  := -lm -lpthread

BUILD    := build

.PHONY: all clean

all: $(BUILD)/train_cap $(BUILD)/eval_cap $(BUILD)/probe_cap $(BUILD)/bench_7c_s5 $(BUILD)/bench_7c_s5_h4_split $(BUILD)/bench_7c_books

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/p5_engine.o: $(P5)/src/p5_engine.c $(P5)/include/p5_engine.h | $(BUILD)
	$(CC) $(CFLAGS_P5) -c $< -o $@

$(BUILD)/train_cap: $(P7B)/src/train_cap.cpp $(BUILD)/p5_engine.o $(P7B)/include/cap_common.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS_P5) $< $(BUILD)/p5_engine.o -o $@ $(LDFLAGS_P5)

$(BUILD)/eval_cap: $(P7B)/src/eval_cap.cpp $(BUILD)/p5_engine.o $(P7B)/include/cap_common.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS_P5) $< $(BUILD)/p5_engine.o -o $@ $(LDFLAGS_P5)

$(BUILD)/probe_cap: $(P7B)/src/probe_cap.cpp $(BUILD)/p5_engine.o $(P7B)/include/cap_common.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS_P5) $< $(BUILD)/p5_engine.o -o $@ $(LDFLAGS_P5)

$(BUILD)/bench_7c_books: src/bench_7c_books.cpp $(BUILD)/p5_engine.o $(P5)/include/p5_engine.h $(P3)/include/bpe_codec.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS_P5) $< $(BUILD)/p5_engine.o -o $@ $(LDFLAGS_P5)

$(BUILD)/cr_math_kernels.o: $(CR)/src/math_kernels.c $(CR)/include/math_kernels.h | $(BUILD)
	$(CC) $(CFLAGS_CR) -c $< -o $@

$(BUILD)/cr_model.o: $(CR)/src/model.c $(CR)/include/model.h $(CR)/include/math_kernels.h | $(BUILD)
	$(CC) $(CFLAGS_CR) -c $< -o $@

$(BUILD)/bench_7c_s5: src/bench_7c_s5.cpp $(BUILD)/cr_math_kernels.o $(BUILD)/cr_model.o $(CR)/src/benchmarks.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS_CR) $< $(BUILD)/cr_math_kernels.o $(BUILD)/cr_model.o -o $@ $(LDFLAGS_CR)

$(BUILD)/bench_7c_s5_h4_split: src/bench_7c_s5_h4_split.cpp $(BUILD)/cr_math_kernels.o $(BUILD)/cr_model.o $(CR)/src/benchmarks.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS_CR) $< $(BUILD)/cr_math_kernels.o $(BUILD)/cr_model.o -o $@ $(LDFLAGS_CR)

clean:
	rm -rf $(BUILD)
