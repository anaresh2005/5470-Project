# Build on Perlmutter: source scripts/env.sh && make
ifndef NCCL_HOME
$(error NCCL_HOME is not set. Run: source scripts/env.sh)
endif

NVCC     ?= nvcc
CXXFLAGS := -std=c++17 -O3 -diag-suppress=177 -I$(NCCL_HOME)/include
LDFLAGS  := -L$(NCCL_HOME)/lib
LDLIBS   := -lnccl
SRC_DIR  := stragglar/stragglar

all: build/allreduce4 build/allreduce8 build/mp_sendrecv

build/allreduce4: $(SRC_DIR)/allreduce_4GPU.cu
build/allreduce8: $(SRC_DIR)/allreduce_8GPU.cu

build/allreduce4 build/allreduce8:
	@mkdir -p build
	$(NVCC) $(CXXFLAGS) -o $@ $< $(LDFLAGS) $(LDLIBS)

build/mp_sendrecv: tests/mp_sendrecv.cu
	@mkdir -p build
	$(NVCC) $(CXXFLAGS) -I$(MPICH_DIR)/include -o $@ $< $(LDFLAGS) -L$(MPICH_DIR)/lib -lmpi_gnu $(LDLIBS)

clean:
	rm -rf build

.PHONY: all clean

# Aneesh's one-process / four-GPU correctness and timing harness.
build/harness4: harness/allreduce.cu harness/handwritten.cu harness/generated.cu harness/common.h harness/validation.h gen/gen_n4.cu gen/gen_stragglar.h $(SRC_DIR)/allreduce_4GPU.cu
	@mkdir -p build
	$(NVCC) $(CXXFLAGS) -o $@ harness/allreduce.cu harness/handwritten.cu harness/generated.cu $(LDFLAGS) $(LDLIBS)

harness: build/harness4
.PHONY: harness

# Multi-process (one MPI rank per GPU) harnesses for 4 GPUs (1 node) and 8 GPUs (2 nodes).
gen/gen_n4_mp.cu: compiler/codegen.py ir/n4.json
	python3 compiler/codegen.py --mp ir/n4.json $@

gen/gen_n8_mp.cu: compiler/codegen.py ir/n8.json
	python3 compiler/codegen.py --mp ir/n8.json $@

build/harness_mp4: harness/mp_allreduce.cu harness/generated_mp.cu harness/common.h harness/validation.h gen/gen_n4_mp.cu gen/gen_stragglar_mp.h
	@mkdir -p build
	$(NVCC) $(CXXFLAGS) -I$(MPICH_DIR)/include -DGEN_MP_SOURCE='"../gen/gen_n4_mp.cu"' -o $@ harness/mp_allreduce.cu harness/generated_mp.cu $(LDFLAGS) -L$(MPICH_DIR)/lib -lmpi_gnu $(LDLIBS)

build/harness_mp8: harness/mp_allreduce.cu harness/generated_mp.cu harness/common.h harness/validation.h gen/gen_n8_mp.cu gen/gen_stragglar_mp.h
	@mkdir -p build
	$(NVCC) $(CXXFLAGS) -I$(MPICH_DIR)/include -DGEN_MP_SOURCE='"../gen/gen_n8_mp.cu"' -o $@ harness/mp_allreduce.cu harness/generated_mp.cu $(LDFLAGS) -L$(MPICH_DIR)/lib -lmpi_gnu $(LDLIBS)

harness-mp: build/harness_mp4 build/harness_mp8
.PHONY: harness-mp

# Wave-pipelined multi-process builds (e.g. make build/harness_mp4_p4 build/harness_mp8_p8).
gen/gen_n4_mp_p%.cu: compiler/codegen.py ir/n4.json
	python3 compiler/codegen.py --mp --pipeline $* ir/n4.json $@

gen/gen_n8_mp_p%.cu: compiler/codegen.py ir/n8.json
	python3 compiler/codegen.py --mp --pipeline $* ir/n8.json $@

build/harness_mp4_p%: harness/mp_allreduce.cu harness/generated_mp.cu harness/common.h harness/validation.h gen/gen_n4_mp_p%.cu gen/gen_stragglar_mp.h
	@mkdir -p build
	$(NVCC) $(CXXFLAGS) -I$(MPICH_DIR)/include -DGEN_MP_SOURCE='"../gen/gen_n4_mp_p$*.cu"' -o $@ harness/mp_allreduce.cu harness/generated_mp.cu $(LDFLAGS) -L$(MPICH_DIR)/lib -lmpi_gnu $(LDLIBS)

build/harness_mp8_p%: harness/mp_allreduce.cu harness/generated_mp.cu harness/common.h harness/validation.h gen/gen_n8_mp_p%.cu gen/gen_stragglar_mp.h
	@mkdir -p build
	$(NVCC) $(CXXFLAGS) -I$(MPICH_DIR)/include -DGEN_MP_SOURCE='"../gen/gen_n8_mp_p$*.cu"' -o $@ harness/mp_allreduce.cu harness/generated_mp.cu $(LDFLAGS) -L$(MPICH_DIR)/lib -lmpi_gnu $(LDLIBS)

harness-mp-pipe: build/harness_mp4_p4 build/harness_mp4_p8 build/harness_mp8_p4 build/harness_mp8_p8
.PHONY: harness-mp-pipe

# Fused single-node NVLink P2P backend for 4 GPUs (e.g. make harness4-p2p).
gen/gen_n4_p2p_p%.cu: compiler/codegen.py ir/n4.json
	python3 compiler/codegen.py --p2p --pipeline $* ir/n4.json $@

build/harness4_p2p_p%: harness/allreduce.cu harness/handwritten.cu harness/common.h harness/validation.h gen/gen_n4_p2p_p%.cu gen/gen_stragglar.h $(SRC_DIR)/allreduce_4GPU.cu
	@mkdir -p build
	$(NVCC) $(CXXFLAGS) -Igen -o $@ harness/allreduce.cu harness/handwritten.cu gen/gen_n4_p2p_p$*.cu $(LDFLAGS) $(LDLIBS)

harness4-p2p: build/harness4_p2p_p1 build/harness4_p2p_p4
.PHONY: harness4-p2p

# Two-straggler (k=2) interleaved 8-GPU harness (FINAL_PLAN Item 4 Phase 2).
gen/gen_n8_k2_mp.cu: compiler/codegen.py ir/k2/n8_interleaved.json
	python3 compiler/codegen.py --mp ir/k2/n8_interleaved.json $@

build/harness_mp8_k2: harness/mp_allreduce.cu harness/generated_mp.cu harness/common.h harness/validation.h gen/gen_n8_k2_mp.cu gen/gen_stragglar_mp.h
	@mkdir -p build
	$(NVCC) $(CXXFLAGS) -I$(MPICH_DIR)/include -DNUM_STRAGGLERS=2 -DGEN_MP_SOURCE='"../gen/gen_n8_k2_mp.cu"' -o $@ harness/mp_allreduce.cu harness/generated_mp.cu $(LDFLAGS) -L$(MPICH_DIR)/lib -lmpi_gnu $(LDLIBS)

harness-k2: build/harness_mp8 build/harness_mp8_k2
.PHONY: harness-k2

# Shared library for Item 5 PyTorch ResNet-50 training benchmark (ctypes, no MPI needed).
# -arch=sm_80 emits native A100 SASS so PyTorch's CUDA runtime never has to JIT CUDA 13.2 PTX.
build/libstragglar_mp8.so: train/stragglar_ext.cu gen/gen_n8_mp.cu gen/gen_stragglar_mp.h
	@mkdir -p build
	$(NVCC) $(CXXFLAGS) -arch=sm_80 -shared -Xcompiler -fPIC -o $@ train/stragglar_ext.cu gen/gen_n8_mp.cu $(LDFLAGS) $(LDLIBS)

train-lib: build/libstragglar_mp8.so
.PHONY: train-lib
