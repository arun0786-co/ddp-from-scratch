#pragma once
// A multilayer perceptron trained with SGD, data-parallel over GPUs.
//
// Every GPU holds a full copy of the model and takes its own slice of each global batch.
// After the backward pass the gradients are summed over GPUs with an all-reduce, so every
// copy applies the same update and the copies stay identical. The loss is the mean over
// the global batch, so the summed gradient is exactly the full-batch gradient.
//
// Gradients live in one flat buffer per GPU, layer after layer. Without overlap, the whole
// buffer is reduced once the backward pass is done. With overlap, each layer's slice is
// handed to the communication stream as soon as the backward pass has produced it, and is
// reduced while the earlier layers' gradients are still being computed, like the buckets
// of PyTorch's DistributedDataParallel.
//
// Data: inputs drawn from a normal distribution, labels from a fixed random linear
// "teacher" (the argmax of x T), so the task is learnable and fully reproducible.

#include <cmath>
#include <memory>
#include <random>

#include "collectives.cuh"

namespace ddp {

// ------------------------------------------------------------------ kernels
__global__ void bias_act(float* __restrict__ y, const float* __restrict__ b, int rows, int cols, bool relu) {
    const size_t n = size_t(rows) * cols;
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
        float v = y[i] + b[i % cols];
        y[i] = relu ? fmaxf(v, 0.0f) : v;
    }
}

// the ReLU's gradient: zero where the output was zero
__global__ void relu_back(float* __restrict__ dy, const float* __restrict__ y, size_t n) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
        if (y[i] <= 0.0f) dy[i] = 0.0f;
}

__global__ void bias_grad(const float* __restrict__ dy, float* __restrict__ db, int rows, int cols) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= cols) return;
    float s = 0.0f;
    for (int i = 0; i < rows; ++i) s += dy[size_t(i) * cols + j];
    db[j] = s;
}

// softmax cross-entropy per row; dlogits is (softmax - onehot) / global batch; the loss sum is added to *loss
__global__ void softmax_xent(const float* __restrict__ logits, const int* __restrict__ labels, float* __restrict__ dlogits,
                             float* __restrict__ loss, int rows, int cols, float inv_batch) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    const float* z = logits + size_t(i) * cols;
    float m = -INFINITY;
    for (int c = 0; c < cols; ++c) m = fmaxf(m, z[c]);
    float s = 0.0f;
    for (int c = 0; c < cols; ++c) s += expf(z[c] - m);
    const int y = labels[i];
    for (int c = 0; c < cols; ++c) dlogits[size_t(i) * cols + c] = (expf(z[c] - m) / s - (c == y)) * inv_batch;
    atomicAdd(loss, (m + logf(s) - z[y]) * inv_batch);
}

__global__ void sgd(float* __restrict__ w, const float* __restrict__ g, size_t n, float lr) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
        w[i] -= lr * g[i];
}

// ------------------------------------------------------------------ data
struct Data {
    int dim, classes, samples;
    std::vector<float> x;
    std::vector<int> y;
};

inline Data make_data(int samples, int dim, int classes, unsigned seed) {
    Data d{dim, classes, samples, std::vector<float>(size_t(samples) * dim), std::vector<int>(samples)};
    std::mt19937 rng(seed);
    std::normal_distribution<float> g(0.0f, 1.0f);
    std::vector<float> teacher(size_t(dim) * classes);
    for (float& t : teacher) t = g(rng);
    for (float& v : d.x) v = g(rng);
    for (int i = 0; i < samples; ++i) {
        int best = 0;
        float bv = -INFINITY;
        for (int c = 0; c < classes; ++c) {
            float s = 0;
            for (int k = 0; k < dim; ++k) s += d.x[size_t(i) * dim + k] * teacher[size_t(k) * classes + c];
            if (s > bv) bv = s, best = c;
        }
        d.y[i] = best;
    }
    return d;
}

// ------------------------------------------------------------------ one GPU's replica
struct Replica {
    int dev;
    cublasHandle_t blas;
    cudaStream_t stream;
    std::vector<int> sizes;              // layer widths, input first
    float *params = nullptr, *grads = nullptr;
    std::vector<size_t> w_off, b_off;    // offsets of each layer's W and b in params / grads
    size_t nparams = 0;
    std::vector<float*> act;             // activations: act[0] is the input batch
    float *dact_a = nullptr, *dact_b = nullptr;
    float *data_x = nullptr, *loss = nullptr;
    int* data_y = nullptr;
    int local_batch = 0;
};

class Trainer {
  public:
    // n GPUs, each taking `local_batch` rows of every global batch
    Trainer(int n, std::vector<int> sizes, int local_batch, const Data& data, unsigned seed)
        : n_(n), sizes_(std::move(sizes)), local_(local_batch), data_(data) {
        size_t np = 0;
        for (size_t l = 0; l + 1 < sizes_.size(); ++l) np += size_t(sizes_[l]) * sizes_[l + 1] + sizes_[l + 1];
        // He initialisation, the same numbers on every GPU
        std::vector<float> init(np);
        std::mt19937 rng(seed);
        size_t at = 0;
        for (size_t l = 0; l + 1 < sizes_.size(); ++l) {
            std::normal_distribution<float> g(0.0f, std::sqrt(2.0f / sizes_[l]));
            for (size_t k = 0; k < size_t(sizes_[l]) * sizes_[l + 1]; ++k) init[at++] = g(rng);
            for (int k = 0; k < sizes_[l + 1]; ++k) init[at++] = 0.0f;
        }
        for (int i = 0; i < n; ++i) {
            Replica r;
            r.dev = i;
            r.sizes = sizes_;
            r.local_batch = local_batch;
            CK(cudaSetDevice(i));
            CB(cublasCreate(&r.blas));
            CK(cudaStreamCreateWithFlags(&r.stream, cudaStreamNonBlocking));
            CB(cublasSetStream(r.blas, r.stream));
            r.nparams = np;
            CK(cudaMalloc(&r.params, np * sizeof(float)));
            CK(cudaMalloc(&r.grads, np * sizeof(float)));
            CK(cudaMemcpy(r.params, init.data(), np * sizeof(float), cudaMemcpyHostToDevice));
            size_t off = 0;
            int widest = 0;
            for (size_t l = 0; l + 1 < sizes_.size(); ++l) {
                r.w_off.push_back(off);
                off += size_t(sizes_[l]) * sizes_[l + 1];
                r.b_off.push_back(off);
                off += sizes_[l + 1];
            }
            for (int s : sizes_) widest = std::max(widest, s);
            r.act.resize(sizes_.size());
            for (size_t l = 0; l < sizes_.size(); ++l) CK(cudaMalloc(&r.act[l], size_t(local_batch) * sizes_[l] * sizeof(float)));
            CK(cudaMalloc(&r.dact_a, size_t(local_batch) * widest * sizeof(float)));
            CK(cudaMalloc(&r.dact_b, size_t(local_batch) * widest * sizeof(float)));
            CK(cudaMalloc(&r.data_x, data.x.size() * sizeof(float)));
            CK(cudaMalloc(&r.data_y, data.y.size() * sizeof(int)));
            CK(cudaMalloc(&r.loss, sizeof(float)));
            CK(cudaMemcpy(r.data_x, data.x.data(), data.x.size() * sizeof(float), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(r.data_y, data.y.data(), data.y.size() * sizeof(int), cudaMemcpyHostToDevice));
            reps_.push_back(r);
        }
        comm_ = std::make_unique<Comm>(n, np);
        for (int i = 0; i < n; ++i) {
            CK(cudaSetDevice(i));
            cudaEvent_t e;
            CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
            done_.push_back(e);
        }
    }
    ~Trainer() {
        for (Replica& r : reps_) {
            cudaSetDevice(r.dev);
            cublasDestroy(r.blas);
            for (float* a : r.act) cudaFree(a);
            cudaFree(r.params), cudaFree(r.grads), cudaFree(r.dact_a), cudaFree(r.dact_b);
            cudaFree(r.data_x), cudaFree(r.data_y), cudaFree(r.loss);
        }
    }

    size_t nparams() const { return reps_[0].nparams; }
    int gpus() const { return n_; }
    int peer_links() const { return comm_->peer_links(); }

    // one SGD step on global batch `step`; returns nothing until sync() (the loss is in loss())
    void step(int step_index, Algo algo, bool overlap, float lr) {
        const int global = local_ * n_;
        const int start = int((size_t(step_index) * global) % size_t(data_.samples - global + 1));
        const size_t L = sizes_.size() - 1;
        for (int i = 0; i < n_; ++i) {
            Replica& r = reps_[i];
            CK(cudaSetDevice(i));
            CK(cudaMemsetAsync(r.loss, 0, sizeof(float), r.stream));
            const float* x = r.data_x + size_t(start + i * local_) * data_.dim;
            forward(r, x);
            softmax_xent<<<(local_ + 127) / 128, 128, 0, r.stream>>>(
                r.act[L], r.data_y + start + i * local_, r.dact_a, r.loss, local_, sizes_[L], 1.0f / global);
        }
        // backward, last layer first, all GPUs interleaved so their work overlaps
        std::vector<cudaStream_t> compute(n_);
        for (int i = 0; i < n_; ++i) compute[i] = reps_[i].stream;
        for (size_t l = L; l-- > 0;) {
            for (int i = 0; i < n_; ++i) backward_layer(reps_[i], l);
            if (overlap && n_ > 1) {
                comm_->after(compute);  // this layer's gradient is ready: reduce it now
                std::vector<float*> g(n_);
                for (int i = 0; i < n_; ++i) g[i] = reps_[i].grads + reps_[i].w_off[l];
                const size_t count = size_t(sizes_[l]) * sizes_[l + 1] + sizes_[l + 1];
                comm_->allreduce(algo, g, count);
            }
        }
        if (!overlap && n_ > 1) {
            comm_->after(compute);
            std::vector<float*> g(n_);
            for (int i = 0; i < n_; ++i) g[i] = reps_[i].grads;
            comm_->allreduce(algo, g, nparams());
        }
        for (int i = 0; i < n_; ++i) {
            Replica& r = reps_[i];
            CK(cudaSetDevice(i));
            if (n_ > 1) {  // the update waits for the reduction
                CK(cudaEventRecord(done_[i], comm_->stream(i)));
                CK(cudaStreamWaitEvent(r.stream, done_[i], 0));
            }
            sgd<<<512, 256, 0, r.stream>>>(r.params, r.grads, r.nparams, lr);
        }
    }

    void sync() {
        for (Replica& r : reps_) {
            CK(cudaSetDevice(r.dev));
            CK(cudaStreamSynchronize(r.stream));
        }
        comm_->sync();
    }

    // the global batch's mean loss (each GPU holds its share)
    float loss() {
        sync();
        float total = 0;
        for (Replica& r : reps_) {
            float v;
            CK(cudaSetDevice(r.dev));
            CK(cudaMemcpy(&v, r.loss, sizeof v, cudaMemcpyDeviceToHost));
            total += v;
        }
        return total;
    }

    std::vector<float> params(int gpu) {
        sync();
        std::vector<float> h(nparams());
        CK(cudaSetDevice(gpu));
        CK(cudaMemcpy(h.data(), reps_[gpu].params, h.size() * sizeof(float), cudaMemcpyDeviceToHost));
        return h;
    }

  private:
    int n_;
    std::vector<int> sizes_;
    int local_;
    const Data& data_;
    std::vector<Replica> reps_;
    std::unique_ptr<Comm> comm_;
    std::vector<cudaEvent_t> done_;

    // row-major Y (B x out) = X (B x in) W (in x out): in cuBLAS's column-major terms, Y^T = W^T X^T
    void forward(Replica& r, const float* x) {
        const float one = 1.0f, zero = 0.0f;
        CK(cudaMemcpyAsync(r.act[0], x, size_t(local_) * sizes_[0] * sizeof(float), cudaMemcpyDeviceToDevice, r.stream));
        for (size_t l = 0; l + 1 < sizes_.size(); ++l) {
            const int in = sizes_[l], out = sizes_[l + 1];
            CB(cublasSgemm(r.blas, CUBLAS_OP_N, CUBLAS_OP_N, out, local_, in, &one, r.params + r.w_off[l], out,
                           r.act[l], in, &zero, r.act[l + 1], out));
            const bool relu = l + 2 < sizes_.size();
            bias_act<<<256, 256, 0, r.stream>>>(r.act[l + 1], r.params + r.b_off[l], local_, out, relu);
        }
    }

    // dact_a holds dY for layer l's output; computes dW, db, and dX (into dact_b, then swaps)
    void backward_layer(Replica& r, size_t l) {
        CK(cudaSetDevice(r.dev));
        const float one = 1.0f, zero = 0.0f;
        const int in = sizes_[l], out = sizes_[l + 1];
        if (l + 2 < sizes_.size())  // hidden layers have a ReLU
            relu_back<<<256, 256, 0, r.stream>>>(r.dact_a, r.act[l + 1], size_t(local_) * out);
        // dW (in x out) = X^T dY  ->  dW^T = dY^T X
        CB(cublasSgemm(r.blas, CUBLAS_OP_N, CUBLAS_OP_T, out, in, local_, &one, r.dact_a, out, r.act[l], in, &zero,
                       r.grads + r.w_off[l], out));
        bias_grad<<<(out + 255) / 256, 256, 0, r.stream>>>(r.dact_a, r.grads + r.b_off[l], local_, out);
        if (l > 0) {  // dX (B x in) = dY W^T  ->  dX^T = W dY^T
            CB(cublasSgemm(r.blas, CUBLAS_OP_T, CUBLAS_OP_N, in, local_, out, &one, r.params + r.w_off[l], out,
                           r.dact_a, out, &zero, r.dact_b, in));
            std::swap(r.dact_a, r.dact_b);
        }
    }
};

}  // namespace ddp
