#pragma once
// All-reduce (sum) of one float buffer per GPU, three ways, all driven from one process:
//
//   naive  every GPU's buffer is copied to GPU 0, summed there, and copied back. GPU 0's
//          links carry 2 (n - 1) whole buffers, one after another.
//   ring   the buffer is cut into n chunks. In n - 1 reduce-scatter steps each GPU passes a
//          chunk to its neighbour, which adds it to its own copy; after them GPU i holds the
//          full sum of one chunk. In n - 1 all-gather steps the summed chunks go round the
//          ring. Every GPU sends and receives 2 (n - 1) / n of the buffer, at the same time
//          on every link, whatever n is.
//   nccl   NVIDIA's library, the reference.
//
// The copies are cudaMemcpyPeerAsync: direct over PCIe when the two GPUs can reach each
// other's memory, staged through the host by the driver otherwise. Each GPU has its own
// stream; a step on one GPU waits for the step before it on its neighbour through events.

#include <cmath>

#include "common.cuh"

__global__ void add_into(float* __restrict__ dst, const float* __restrict__ src, size_t n) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
        dst[i] += src[i];
}

__global__ void scale(float* __restrict__ x, size_t n, float s) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
        x[i] *= s;
}

enum class Algo { Naive, Ring, Nccl };
inline const char* algo_name(Algo a) { return a == Algo::Naive ? "naive" : a == Algo::Ring ? "ring" : "nccl"; }

class Comm {
  public:
    // devices 0..n-1; `max_count` floats is the largest buffer that will be reduced
    Comm(int n, size_t max_count) : n_(n), max_(max_count) {
        streams_.resize(n);
        events_.resize(n);
        scratch_.resize(n);
        nccl_.resize(n);
        std::vector<int> devs(n);
        for (int i = 0; i < n; ++i) {
            devs[i] = i;
            CK(cudaSetDevice(i));
            CK(cudaStreamCreateWithFlags(&streams_[i], cudaStreamNonBlocking));
            CK(cudaEventCreateWithFlags(&events_[i], cudaEventDisableTiming));
            // the ring needs one chunk of scratch, the naive scheme a whole buffer on GPU 0
            const size_t cap = i == 0 ? max_count : (max_count + n - 1) / n;
            CK(cudaMalloc(&scratch_[i], std::max<size_t>(cap, 1) * sizeof(float)));
            for (int j = 0; j < n; ++j) {
                if (j == i) continue;
                int can = 0;
                CK(cudaDeviceCanAccessPeer(&can, i, j));
                if (can) {
                    cudaError_t e = cudaDeviceEnablePeerAccess(j, 0);
                    if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) CK(e);
                    cudaGetLastError();
                    ++peer_links_;
                }
            }
        }
        CN(ncclCommInitAll(nccl_.data(), n, devs.data()));
    }
    ~Comm() {
        for (int i = 0; i < n_; ++i) {
            cudaSetDevice(i);
            ncclCommDestroy(nccl_[i]);
            cudaFree(scratch_[i]);
            cudaStreamDestroy(streams_[i]);
            cudaEventDestroy(events_[i]);
        }
    }
    Comm(const Comm&) = delete;
    Comm& operator=(const Comm&) = delete;

    int size() const { return n_; }
    int peer_links() const { return peer_links_; }  // ordered pairs with direct access
    cudaStream_t stream(int i) const { return streams_[i]; }

    // make the communication streams wait for work already queued on `on[i]`
    void after(const std::vector<cudaStream_t>& on) {
        for (int i = 0; i < n_; ++i) {
            CK(cudaSetDevice(i));
            cudaEvent_t e;
            CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
            CK(cudaEventRecord(e, on[i]));
            CK(cudaStreamWaitEvent(streams_[i], e, 0));
            CK(cudaEventDestroy(e));
        }
    }

    // buf[i] lives on GPU i; afterwards every buf[i] holds the elementwise sum (times `mult`)
    void allreduce(Algo a, const std::vector<float*>& buf, size_t count, float mult = 1.0f) {
        if (count > max_) {
            std::fprintf(stderr, "allreduce of %zu floats, more than the %zu prepared for\n", count, max_);
            std::exit(1);
        }
        if (n_ == 1 || count == 0) {
            if (mult != 1.0f && count) launch_scale(0, buf[0], count, mult);
            return;
        }
        if (a == Algo::Nccl) {
            CN(ncclGroupStart());
            for (int i = 0; i < n_; ++i) CN(ncclAllReduce(buf[i], buf[i], count, ncclFloat, ncclSum, nccl_[i], streams_[i]));
            CN(ncclGroupEnd());
        } else {
            if (a == Algo::Naive)
                naive(buf, count);
            else
                ring(buf, count);
            // buf[i] is read by other GPUs' streams (GPU 0's by every copy back in the naive
            // scheme, GPU i's by GPU i + 1 in the ring's last step). Work that waits on stream i
            // may overwrite buf[i], so stream i must not finish before those reads have.
            barrier();
        }
        if (mult != 1.0f)
            for (int i = 0; i < n_; ++i) launch_scale(i, buf[i], count, mult);
    }

    void sync() {
        for (int i = 0; i < n_; ++i) {
            CK(cudaSetDevice(i));
            CK(cudaStreamSynchronize(streams_[i]));
        }
    }

  private:
    int n_;
    size_t max_;
    int peer_links_ = 0;
    std::vector<cudaStream_t> streams_;
    std::vector<cudaEvent_t> events_;
    std::vector<float*> scratch_;
    std::vector<ncclComm_t> nccl_;

    void launch_scale(int i, float* x, size_t count, float s) {
        CK(cudaSetDevice(i));
        scale<<<256, 256, 0, streams_[i]>>>(x, count, s);
    }
    void record(int i) {
        CK(cudaSetDevice(i));
        CK(cudaEventRecord(events_[i], streams_[i]));
    }
    void wait(int i, int on) {
        CK(cudaSetDevice(i));
        CK(cudaStreamWaitEvent(streams_[i], events_[on], 0));
    }
    // every stream waits for every other: used between the ring's two phases
    void barrier() {
        for (int i = 0; i < n_; ++i) record(i);
        for (int i = 0; i < n_; ++i)
            for (int j = 0; j < n_; ++j)
                if (i != j) wait(i, j);
    }

    void naive(const std::vector<float*>& buf, size_t count) {
        const size_t bytes = count * sizeof(float);
        for (int i = 1; i < n_; ++i) record(i);
        for (int i = 1; i < n_; ++i) {
            wait(0, i);
            CK(cudaSetDevice(0));
            CK(cudaMemcpyPeerAsync(scratch_[0], 0, buf[i], i, bytes, streams_[0]));
            add_into<<<256, 256, 0, streams_[0]>>>(buf[0], scratch_[0], count);
        }
        record(0);
        for (int i = 1; i < n_; ++i) {
            wait(i, 0);
            CK(cudaSetDevice(i));
            CK(cudaMemcpyPeerAsync(buf[i], i, buf[0], 0, bytes, streams_[i]));
        }
    }

    void ring(const std::vector<float*>& buf, size_t count) {
        const size_t chunk = (count + n_ - 1) / n_;
        auto first = [&](int c) { return std::min(count, size_t(c) * chunk); };
        auto len = [&](int c) { return std::min(count, size_t(c + 1) * chunk) - first(c); };
        auto mod = [&](int x) { return ((x % n_) + n_) % n_; };
        for (int i = 0; i < n_; ++i) record(i);  // start after whatever came before on each stream
        // reduce-scatter: at step s, GPU i sends chunk i - s to GPU i + 1, which adds it in
        for (int s = 0; s < n_ - 1; ++s) {
            for (int i = 0; i < n_; ++i) {
                const int r = mod(i + 1), c = mod(i - s);
                if (!len(c)) continue;
                wait(r, i);
                CK(cudaSetDevice(r));
                CK(cudaMemcpyPeerAsync(scratch_[r], r, buf[i] + first(c), i, len(c) * sizeof(float), streams_[r]));
                add_into<<<256, 256, 0, streams_[r]>>>(buf[r] + first(c), scratch_[r], len(c));
            }
            for (int i = 0; i < n_; ++i) record(i);
        }
        barrier();
        // GPU i now holds the full sum of chunk i + 1. all-gather: at step s, GPU i sends
        // chunk i + 1 - s to GPU i + 1, which overwrites its copy
        for (int s = 0; s < n_ - 1; ++s) {
            for (int i = 0; i < n_; ++i) {
                const int r = mod(i + 1), c = mod(i + 1 - s);
                if (!len(c)) continue;
                wait(r, i);
                CK(cudaSetDevice(r));
                CK(cudaMemcpyPeerAsync(buf[r] + first(c), r, buf[i] + first(c), i, len(c) * sizeof(float), streams_[r]));
            }
            for (int i = 0; i < n_; ++i) record(i);
        }
    }
};
