CC       := gcc
CXX      := g++
CFLAGS   := -std=c11 -O3 -march=native -fopenmp -fno-math-errno -Wall -Wextra -Werror -Iinclude
CXXFLAGS := -std=c++20 -O3 -march=native -fopenmp -fno-math-errno -Wall -Wextra -Werror -Iinclude -I../phase3_scale/include
LDFLAGS  := -fopenmp -lm

BUILD := build

.PHONY: all test h2h needle audit clean

all: $(BUILD)/gradcheck_p4 $(BUILD)/bench_h2h_1m $(BUILD)/bench_needle_cal \
     $(BUILD)/audit_gate_fp64_grad $(BUILD)/audit_gate_stability $(BUILD)/audit_gate_real_prefix

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/p4_engine.o: src/p4_engine.c include/p4_engine.h | $(BUILD)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/p4_engine_fp64.o: src/p4_engine.c include/p4_engine.h | $(BUILD)
	$(CC) $(CFLAGS) -DP4_USE_FP64 -c $< -o $@

$(BUILD)/p3_engine.o: ../phase3_scale/src/phase3_engine.c ../phase3_scale/include/phase3_engine.h | $(BUILD)
	$(CC) $(CFLAGS) -I../phase3_scale/include -c $< -o $@

$(BUILD)/gradcheck_p4: src/gradcheck_p4.cpp $(BUILD)/p4_engine.o | $(BUILD)
	$(CXX) $(CXXFLAGS) $< $(BUILD)/p4_engine.o -o $@ $(LDFLAGS)

$(BUILD)/bench_h2h_1m: src/bench_h2h_1m.cpp $(BUILD)/p4_engine.o | $(BUILD)
	$(CXX) $(CXXFLAGS) $< $(BUILD)/p4_engine.o -o $@ $(LDFLAGS)

$(BUILD)/bench_needle_cal: src/bench_needle_cal.cpp $(BUILD)/p4_engine.o | $(BUILD)
	$(CXX) $(CXXFLAGS) $< $(BUILD)/p4_engine.o -o $@ $(LDFLAGS)

$(BUILD)/bench_needle_long512: src/bench_needle_long512.cpp $(BUILD)/p4_engine.o | $(BUILD)
	$(CXX) $(CXXFLAGS) $< $(BUILD)/p4_engine.o -o $@ $(LDFLAGS)

$(BUILD)/audit_gate_fp64_grad: src/audit_gate_fp64_grad.cpp $(BUILD)/p4_engine_fp64.o | $(BUILD)
	$(CXX) $(CXXFLAGS) -DP4_USE_FP64 $< $(BUILD)/p4_engine_fp64.o -o $@ $(LDFLAGS)

$(BUILD)/audit_gate_stability: src/audit_gate_stability.cpp $(BUILD)/p4_engine.o | $(BUILD)
	$(CXX) $(CXXFLAGS) $< $(BUILD)/p4_engine.o -o $@ $(LDFLAGS)

$(BUILD)/audit_gate_real_prefix: src/audit_gate_real_prefix.cpp $(BUILD)/p3_engine.o | $(BUILD)
	$(CXX) $(CXXFLAGS) $< $(BUILD)/p3_engine.o -o $@ $(LDFLAGS)

test: $(BUILD)/gradcheck_p4 $(BUILD)/audit_gate_fp64_grad
	./$(BUILD)/gradcheck_p4
	./$(BUILD)/audit_gate_fp64_grad

audit: $(BUILD)/audit_gate_fp64_grad $(BUILD)/audit_gate_stability $(BUILD)/audit_gate_real_prefix
	./$(BUILD)/audit_gate_fp64_grad
	./$(BUILD)/audit_gate_stability
	./$(BUILD)/audit_gate_real_prefix

h2h: $(BUILD)/bench_h2h_1m
	./$(BUILD)/bench_h2h_1m --all

needle: $(BUILD)/bench_needle_cal
	./$(BUILD)/bench_needle_cal

clean:
	rm -rf $(BUILD)
