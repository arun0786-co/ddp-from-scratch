// ddp_test: the collectives and the data-parallel trainer, on every GPU the job has.
//
// 1. All-reduce: integer-valued floats, so the sum is exact and every GPU's result must
//    equal the CPU's bit for bit. Sizes 1, 3, 1000 and 2^20 + 7 (not divisible by the GPU
//    count), with 2, 3 and 4 GPUs, for all three algorithms. Then each GPU overwrites its
//    buffer as soon as its own stream is past the all-reduce, and the results must still
//    be exact (no other GPU may still be reading it).
// 2. Data-parallel training equals one GPU on the whole batch: after 5 SGD steps the
//    parameters on every GPU agree with the single-GPU run to within float rounding, for
//    every algorithm with and without overlap. The copies on different GPUs must be
//    identical to each other bit for bit.
// 3. The loss falls.

#include <cstring>

#include "train.cuh"

static int failures = 0;

static void report(bool ok, const char* fmt, double a = 0, double b = 0) {
    std::printf("%s ", ok ? "ok  " : "FAIL");
    std::printf(fmt, a, b);
    std::printf("\n");
    failures += !ok;
}

static void allreduce_case(int n, size_t count, Algo a) {
    Comm comm(n, count);
    std::vector<float*> buf(n);
    std::vector<double> want(count, 0.0);
    std::mt19937 rng(unsigned(count * 7 + n));
    std::uniform_int_distribution<int> d(-1000, 1000);
    for (int i = 0; i < n; ++i) {
        std::vector<float> h(count);
        for (size_t k = 0; k < count; ++k) {
            h[k] = float(d(rng));
            want[k] += h[k];
        }
        CK(cudaSetDevice(i));
        CK(cudaMalloc(&buf[i], count * sizeof(float)));
        CK(cudaMemcpy(buf[i], h.data(), count * sizeof(float), cudaMemcpyHostToDevice));
    }
    comm.allreduce(a, buf, count);
    comm.sync();
    bool ok = true;
    for (int i = 0; i < n; ++i) {
        std::vector<float> h(count);
        CK(cudaSetDevice(i));
        CK(cudaMemcpy(h.data(), buf[i], count * sizeof(float), cudaMemcpyDeviceToHost));
        for (size_t k = 0; k < count; ++k) ok = ok && double(h[k]) == want[k];
        CK(cudaFree(buf[i]));
    }
    std::printf("%s allreduce %-5s %d GPUs %8zu floats\n", ok ? "ok  " : "FAIL", algo_name(a), n, count);
    failures += !ok;
}

__global__ void fill(float* x, size_t n, float v) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) x[i] = v;
}

// Once GPU i's stream has passed the all-reduce, work queued after it may overwrite buf[i]
// at once, as the next training step does. Each GPU copies its result out and then
// overwrites its buffer on its own stream; if another GPU was still reading that buffer,
// its result picks up the overwrite. 16 MB, so the copies take long enough to tell.
static void reuse_case(int n, Algo a) {
    const size_t count = size_t(1) << 22;
    Comm comm(n, count);
    std::vector<float*> buf(n), out(n);
    for (int i = 0; i < n; ++i) {
        CK(cudaSetDevice(i));
        CK(cudaMalloc(&buf[i], count * sizeof(float)));
        CK(cudaMalloc(&out[i], count * sizeof(float)));
    }
    const float want = n * (n + 1) / 2.0f;
    bool ok = true;
    for (int rep = 0; rep < 5; ++rep) {
        for (int i = 0; i < n; ++i) {
            CK(cudaSetDevice(i));
            fill<<<256, 256, 0, comm.stream(i)>>>(buf[i], count, float(i + 1));
        }
        comm.allreduce(a, buf, count);
        for (int i = 0; i < n; ++i) {
            CK(cudaSetDevice(i));
            CK(cudaMemcpyAsync(out[i], buf[i], count * sizeof(float), cudaMemcpyDeviceToDevice, comm.stream(i)));
            fill<<<256, 256, 0, comm.stream(i)>>>(buf[i], count, -1e6f);
        }
        comm.sync();
        for (int i = 0; i < n; ++i) {
            std::vector<float> h(count);
            CK(cudaSetDevice(i));
            CK(cudaMemcpy(h.data(), out[i], count * sizeof(float), cudaMemcpyDeviceToHost));
            for (float v : h) ok = ok && v == want;
        }
    }
    for (int i = 0; i < n; ++i) {
        CK(cudaSetDevice(i));
        CK(cudaFree(buf[i]));
        CK(cudaFree(out[i]));
    }
    std::printf("%s allreduce %-5s %d GPUs, buffers overwritten right after\n", ok ? "ok  " : "FAIL", algo_name(a), n);
    failures += !ok;
}

int main() {
    const int gpus = std::min(gpu_count(), 4);
    std::printf("%d GPUs\n", gpus);
    if (gpus < 2) {
        std::printf("needs at least 2 GPUs\n");
        return 1;
    }
    for (int n = 2; n <= gpus; ++n)
        for (size_t count : {size_t(1), size_t(3), size_t(1000), (size_t(1) << 20) + 7})
            for (Algo a : {Algo::Naive, Algo::Ring, Algo::Nccl}) allreduce_case(n, count, a);
    for (int n = 2; n <= gpus; ++n)
        for (Algo a : {Algo::Naive, Algo::Ring, Algo::Nccl}) reuse_case(n, a);

    // a small model: 784 -> 256 -> 256 -> 10, global batch 512
    const ddp::Data data = ddp::make_data(8192, 784, 10, 1);
    const std::vector<int> sizes = {784, 256, 256, 10};
    const int global = 512, steps = 5;
    const float lr = 0.05f;
    std::vector<float> ref;
    {
        ddp::Trainer one(1, sizes, global, data, 42);
        for (int s = 0; s < steps; ++s) one.step(s, Algo::Ring, false, lr);
        ref = one.params(0);
    }
    double wmax = 0;
    for (float w : ref) wmax = std::max(wmax, double(std::fabs(w)));
    for (Algo a : {Algo::Naive, Algo::Ring, Algo::Nccl})
        for (bool overlap : {false, true}) {
            ddp::Trainer multi(gpus, sizes, global / gpus, data, 42);
            for (int s = 0; s < steps; ++s) multi.step(s, a, overlap, lr);
            std::vector<float> p0 = multi.params(0);
            double worst = 0;
            for (size_t k = 0; k < ref.size(); ++k) worst = std::max(worst, double(std::fabs(p0[k] - ref[k])));
            bool same = true;
            for (int i = 1; i < gpus; ++i) same = same && multi.params(i) == p0;
            const double rel = worst / wmax;
            std::printf("%s train %-5s %s: largest difference from one GPU %.2e of the largest weight; copies %s\n",
                        rel < 1e-5 && same ? "ok  " : "FAIL", algo_name(a), overlap ? "overlap   " : "no overlap",
                        rel, same ? "identical" : "DIFFER");
            failures += !(rel < 1e-5 && same);
        }
    {
        ddp::Trainer multi(gpus, sizes, global / gpus, data, 42);
        multi.step(0, Algo::Nccl, true, lr);
        const float first = multi.loss();
        for (int s = 1; s < 200; ++s) multi.step(s, Algo::Nccl, true, lr);
        const float last = multi.loss();
        report(last < 0.5f * first, "loss falls: %.3f after one step, %.3f after 200", first, last);
    }
    std::printf(failures ? "%d FAILED\n" : "all passed\n", failures);
    return failures ? 1 : 0;
}
