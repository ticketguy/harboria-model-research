BUILD_DIR ?= build
ASI_DIR ?= /home/ticket/workspaces/lila/source/engine/asi
CFLAGS ?= -O3 -std=c11
CXXFLAGS ?= -O3 -std=c++20
# Pass QUANT_FLAGS=-mpopcnt on a CPU with POPCNT.
QUANT_FLAGS ?= -mpopcnt -mavx2 -mfma

CORE := $(BUILD_DIR)/memory_fabric_core.o $(BUILD_DIR)/memory_fabric_quant.o $(BUILD_DIR)/sha256_hash.o
RUNTIME := $(BUILD_DIR)/memory_fabric_runtime.o
READOUT := $(BUILD_DIR)/memory_fabric_neural_readout.o
MODEL_LIB := -L$(ASI_DIR) -Wl,-rpath,$(ASI_DIR) -llila_asi
MODEL_EVALS := eval_phase_b_neural_readout eval_phase_s_compress_scale test_phase_c_epistemic

.PHONY: all
all: $(BUILD_DIR)/libmemory_fabric.so $(BUILD_DIR)/memory_fabric_daemon \
     $(BUILD_DIR)/test_phase_a_persistence $(addprefix $(BUILD_DIR)/,$(MODEL_EVALS))

$(BUILD_DIR):
	mkdir -p $@

$(BUILD_DIR)/memory_fabric_quant.o: override CFLAGS += $(QUANT_FLAGS)
$(BUILD_DIR)/memory_fabric_core.o: override CFLAGS += $(QUANT_FLAGS)

$(BUILD_DIR)/%.o: %.c Makefile | $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -fPIC -MMD -MP -c $< -o $@

$(BUILD_DIR)/%.o: %.cpp Makefile | $(BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -I$(ASI_DIR) -fPIC -MMD -MP -c $< -o $@

$(BUILD_DIR)/libmemory_fabric.so: $(CORE) $(RUNTIME) $(READOUT)
	$(CXX) $(LDFLAGS) -shared -o $@ $^ $(LDLIBS) -pthread -lm

$(BUILD_DIR)/memory_fabric_daemon: $(BUILD_DIR)/memory_fabric_daemon.o $(CORE) $(RUNTIME)
	$(CXX) $(LDFLAGS) -o $@ $^ $(LDLIBS) -pthread -lm

$(addprefix $(BUILD_DIR)/,$(MODEL_EVALS)): $(BUILD_DIR)/%: $(BUILD_DIR)/%.o $(CORE) $(READOUT)
	$(CXX) $(LDFLAGS) -o $@ $^ $(MODEL_LIB) $(LDLIBS) -pthread -lm

$(BUILD_DIR)/test_phase_a_persistence: $(BUILD_DIR)/test_phase_a_persistence.o $(CORE)
	$(CXX) $(LDFLAGS) -o $@ $^ $(MODEL_LIB) $(LDLIBS) -pthread -lm

-include $(wildcard $(BUILD_DIR)/*.d)