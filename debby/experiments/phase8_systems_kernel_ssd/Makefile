CC := gcc
CFLAGS_AVX512 := -std=c11 -O3 -march=native -mavx512f -mavx512dq -mfma -fopenmp -fno-math-errno -Wall -Wextra -Werror
LDFLAGS_AVX512 := -fopenmp -lm

CFLAGS_SSD := -std=c11 -O3 -march=native -mavx512f -mfma -pthread -fno-math-errno -Wall -Wextra -Werror
LDFLAGS_SSD := -pthread -lm

BUILD_DIR := build
RESULTS_DIR := results

.PHONY: all clean dirs run

all: dirs $(BUILD_DIR)/khl_avx512_bench $(BUILD_DIR)/bench_ssd_slab_stream

dirs:
	@mkdir -p $(BUILD_DIR) $(RESULTS_DIR)

$(BUILD_DIR)/khl_avx512_bench: src/khl_avx512_bench.c | dirs
	$(CC) $(CFLAGS_AVX512) -o $@ $< $(LDFLAGS_AVX512)

$(BUILD_DIR)/bench_ssd_slab_stream: src/bench_ssd_slab_stream.c | dirs
	$(CC) $(CFLAGS_SSD) -o $@ $< $(LDFLAGS_SSD)

clean:
	rm -rf $(BUILD_DIR)
