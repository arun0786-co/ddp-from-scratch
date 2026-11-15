#!/bin/bash
#SBATCH -N 1
#SBATCH -c 16
#SBATCH --gres=gpu:4
#SBATCH --mem=48G
#SBATCH -t 01:00:00
#SBATCH -J ddp
#
# sbatch -A ACCOUNT -p PARTITION [-C FEATURE] -o logs/%x-%j.out jobs/slurm.sh
#
# Four GPUs on one node. Builds in node-local space, runs the tests (and stops if they
# fail), then the benchmark, and copies results/<gpu>_x<count>/ back. CUDA_MODULE, if set,
# is loaded first; NCCL must be installed on the node.
set -uo pipefail
SRC=${SLURM_SUBMIT_DIR:-$PWD}
WORK=${TMPDIR:-/tmp}/ddp-${SLURM_JOB_ID:-$$}
export CUDA_CACHE_PATH=$WORK/nv
export NCCL_DEBUG=${NCCL_DEBUG:-WARN}  # a failed init says why
mkdir -p "$WORK" && cp -r "$SRC/src" "$SRC/Makefile" "$WORK/" && cd "$WORK" || exit 1
if [ -n "${CUDA_MODULE:-}" ]; then module load "$CUDA_MODULE" || exit 1; fi
hostname
# a GPU in a bad state fails everything; stop here so the job says why
if nvidia-smi 2>&1 | grep -qiE "unknown error|requires reset"; then
    echo "a GPU on $(hostname) is in a bad state; resubmit with --exclude=$(hostname)"
    exit 3
fi
nvidia-smi --query-gpu=index,name,pci.bus_id,clocks.sm --format=csv
nvidia-smi topo -m
make -j4 || exit 1
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr 'A-Z' 'a-z' | tr -cd 'a-z0-9' | sed 's/nvidia//; s/geforce//')
n=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
out="results/${gpu}_x$n"
mkdir -p "$out"
nvidia-smi topo -m > "$out/topology.txt"
./build/ddp_test | tee "$out/test.txt" || { echo "TESTS FAILED"; mkdir -p "$SRC/results" && cp -r results/* "$SRC/results/"; exit 1; }
./build/ddp_bench --out "$out"
mkdir -p "$SRC/results" && cp -r results/* "$SRC/results/"
echo "results in $SRC/$out"
cd / && rm -r "$WORK"
