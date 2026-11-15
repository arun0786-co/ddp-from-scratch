NVCC ?= nvcc
GENCODE ?= -gencode arch=compute_61,code=sm_61 -gencode arch=compute_75,code=sm_75
NVFLAGS ?= -O3 -std=c++17 -lineinfo $(GENCODE) -Xcompiler -Wall
HEADERS := src/common.cuh src/collectives.cuh src/train.cuh
LIBS := -lcublas -lnccl

all: build/ddp_test build/ddp_bench

build/ddp_test: src/test.cu $(HEADERS) | build
	$(NVCC) $(NVFLAGS) $< -o $@ $(LIBS)

build/ddp_bench: src/bench.cu $(HEADERS) | build
	$(NVCC) $(NVFLAGS) $< -o $@ $(LIBS)

build:
	mkdir -p build

clean:
	rm -rf build

.PHONY: all clean
