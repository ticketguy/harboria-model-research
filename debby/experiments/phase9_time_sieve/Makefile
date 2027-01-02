CC := gcc
CFLAGS := -std=c11 -O3 -march=native -mavx512f -mavx512dq -mfma -pthread -fno-math-errno -Wall -Wextra -Werror
LDFLAGS := -pthread -lm

BUILD_DIR := build
RESULTS_DIR := results

.PHONY: all clean dirs

all: dirs $(BUILD_DIR)/bench_time_sieve_ssd

dirs:
	@mkdir -p $(BUILD_DIR) $(RESULTS_DIR)

$(BUILD_DIR)/bench_time_sieve_ssd: src/bench_time_sieve_ssd.c | dirs
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS)

clean:
	rm -rf $(BUILD_DIR)
