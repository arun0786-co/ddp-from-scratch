// ddp_bench: all-reduce bandwidth and data-parallel training speed.
//
//   ddp_bench --out results/rtx2080ti_x4
//
// allreduce.csv  the three algorithms on 2 to n GPUs, 4 KB to 256 MB. Bus bandwidth is
//                bytes x 2 (n - 1) / n / time, the traffic a ring moves over each link, so
//                the numbers compare across GPU counts (the convention of nccl-tests).
// training.csv   an MLP 784 -> 2048 -> 2048 -> 2048 -> 10 (10.0 million parameters, 40 MB
//                of gradients), each GPU taking 128, 512 or 2048 samples per step: one GPU,
//                then all GPUs with each algorithm, with and without overlapping the
//                reduction with the backward pass. Median step time over 20 steps.

#include <chrono>
#include <string>

#include "train.cuh"

template <class F>
static double median_ms(int reps, F&& f) {
    std::vector<double> t;
    for (int r = 0; r < reps; ++r) {
        auto a = std::chrono::steady_clock::now();
        f();
        auto b = std::chrono::steady_clock::now();
        t.push_back(std::chrono::duration<double, std::milli>(b - a).count());
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

int main(int argc, char** argv) {
    std::string out = "results/run";
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--out" && i + 1 < argc) out = argv[++i];
    const int gpus = std::min(gpu_count(), 4);
    std::string cmd = "mkdir -p " + out;
    if (std::system(cmd.c_str()) != 0) return 1;

    // ---------------------------------------------------------------- all-reduce
    {
        FILE* f = std::fopen((out + "/allreduce.csv").c_str(), "w");
        std::fprintf(f, "algorithm,gpus,bytes,ms,bus_gb_per_s,peer_links\n");
        const size_t max_count = size_t(64) << 20;  // 256 MB
        for (int n = 2; n <= gpus; ++n) {
            Comm comm(n, max_count);
            std::vector<float*> buf(n);
            for (int i = 0; i < n; ++i) {
                CK(cudaSetDevice(i));
                CK(cudaMalloc(&buf[i], max_count * sizeof(float)));
                CK(cudaMemset(buf[i], 0, max_count * sizeof(float)));
            }
            for (size_t bytes = 4096; bytes <= max_count * sizeof(float); bytes *= 4) {
                const size_t count = bytes / sizeof(float);
                for (Algo a : {Algo::Naive, Algo::Ring, Algo::Nccl}) {
                    comm.allreduce(a, buf, count);  // warm up
                    comm.sync();
                    const int reps = bytes <= (size_t(1) << 20) ? 50 : 7;
                    const double ms = median_ms(reps, [&] {
                        comm.allreduce(a, buf, count);
                        comm.sync();
                    });
                    const double bus = bytes * 2.0 * (n - 1) / n / (ms * 1e6);
                    std::fprintf(f, "%s,%d,%zu,%.4f,%.3f,%d\n", algo_name(a), n, bytes, ms, bus, comm.peer_links());
                    std::fflush(f);
                    std::printf("allreduce %-5s %d GPUs %10zu B %9.3f ms %7.2f GB/s\n", algo_name(a), n, bytes, ms, bus);
                }
            }
            for (int i = 0; i < n; ++i) {
                CK(cudaSetDevice(i));
                CK(cudaFree(buf[i]));
            }
        }
        std::fclose(f);
    }

    // ---------------------------------------------------------------- training
    {
        FILE* f = std::fopen((out + "/training.csv").c_str(), "w");
        std::fprintf(f, "gpus,local_batch,algorithm,overlap,step_ms,samples_per_s,parameters\n");
        const ddp::Data data = ddp::make_data(32768, 784, 10, 1);
        const std::vector<int> sizes = {784, 2048, 2048, 2048, 10};
        for (int local : {128, 512, 2048}) {
            struct Run {
                int n;
                Algo a;
                bool overlap;
            };
            std::vector<Run> runs = {{1, Algo::Ring, false}};
            for (Algo a : {Algo::Naive, Algo::Ring, Algo::Nccl})
                for (bool ov : {false, true}) runs.push_back({gpus, a, ov});
            for (const Run& run : runs) {
                ddp::Trainer t(run.n, sizes, local, data, 7);
                int s = 0;
                for (int w = 0; w < 3; ++w) t.step(s++, run.a, run.overlap, 0.01f);  // warm up
                t.sync();
                const double ms = median_ms(20, [&] {
                    t.step(s++, run.a, run.overlap, 0.01f);
                    t.sync();
                });
                const double sps = run.n * local / (ms * 1e-3);
                std::fprintf(f, "%d,%d,%s,%d,%.4f,%.1f,%zu\n", run.n, local, run.n == 1 ? "none" : algo_name(run.a),
                             run.overlap ? 1 : 0, ms, sps, t.nparams());
                std::fflush(f);
                std::printf("train %d GPUs, %4d per GPU, %-5s %-10s %8.3f ms/step %10.0f samples/s\n", run.n, local,
                            run.n == 1 ? "-" : algo_name(run.a), run.overlap ? "overlap" : "", ms, sps);
            }
        }
        std::fclose(f);
    }
    return 0;
}
