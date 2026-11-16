# Data-parallel training from scratch on 4 GPUs

Data-parallel training in plain CUDA C++, without PyTorch: my own naive and ring
all-reduce, a trainer that splits each batch across GPUs, and overlap of the gradient
reduction with the backward pass. NCCL is the baseline. I ran it on a node with four
RTX 2080 Ti cards. They report no peer access to each other, so every byte between GPUs
goes through host memory, and that ends up shaping most of the results.

What came out of it:

- Training on 4 GPUs matches one GPU on the whole batch. After 5 SGD steps the weights
  are within 6.7e-8 of the single-GPU run (relative to the largest weight) and the four
  copies are bit-for-bit identical, for every algorithm with and without overlap.
- At 256 MB the ring all-reduce holds 5.3 to 5.5 GB/s of bus bandwidth on 2, 3 and 4 GPUs.
  The naive one drops from 2.9 to 1.4 GB/s, because every copy goes through GPU 0, one
  after another.
- On 4 GPUs my ring is within 2% of NCCL for large messages (5.28 against 5.36 GB/s at
  256 MB). Small messages are another story: 0.25 ms against NCCL's 0.05 ms at 4 KB. The
  ring has six dependent steps there and each costs about 40 us.
- Four GPUs only beat one when each has enough work. With 128 samples per GPU they run at
  0.32x the speed of a single GPU, at 512 at 0.86x, and at 2048 at 2.36x (59% scaling
  efficiency, NCCL with overlap). Summing a 40 MB gradient takes about 11.4 ms here, and
  a 2048-sample step is 10 ms of compute.
- Without overlap, a step takes about one GPU's compute plus a standalone 40 MB
  all-reduce. That estimate is within 7% everywhere except NCCL at 2048 per GPU, where the
  real step was 10% faster.
- Overlapping the reduction with the backward pass saves 2.3 to 2.7 ms per step at 2048
  samples per GPU, out of the 6 to 7 ms the backward pass takes.

## Code

`src/collectives.cuh` (206 lines) is the all-reduce. One process drives all the GPUs,
each on its own stream. Copies between GPUs use `cudaMemcpyPeerAsync`, and a step on one
GPU waits for the step it depends on through CUDA events.

The naive version copies every GPU's buffer to GPU 0, adds them there and copies the sum
back, so GPU 0's link carries 2 (n - 1) whole buffers in sequence. The ring cuts the
buffer into n chunks. In n - 1 reduce-scatter steps each GPU sends a chunk to its
neighbour, which adds it to its own copy, and afterwards GPU i holds the full sum of one
chunk. In n - 1 all-gather steps the summed chunks travel round the ring. Every GPU sends
and receives 2 (n - 1) / n of the buffer with all links busy at once, which is why its
time barely depends on n. NCCL (2.26.5) is called through `ncclCommInitAll` and grouped
`ncclAllReduce` calls.

`src/train.cuh` (297 lines) is the trainer: an MLP with ReLU layers, softmax
cross-entropy and plain SGD, on cuBLAS SGEMM. The data are Gaussian inputs labelled by a
fixed random linear "teacher", so the task is learnable and the same on every run. GPU i
takes rows i x local to (i + 1) x local of each global batch. The loss is the mean over
the whole global batch, so the summed gradient is exactly the full-batch gradient and
every copy applies the same update.

Gradients sit in one flat buffer, layer after layer. Without overlap the whole buffer is
reduced once the backward pass ends. With overlap, each layer's slice goes to the
communication streams as soon as the backward pass has produced it, and is reduced while
the earlier layers' gradients are still being computed. It's the same idea as the
gradient buckets in PyTorch's DistributedDataParallel. The SGD update on each GPU waits
for an event recorded after the last reduction.

## Running it

Needs at least 2 NVIDIA GPUs in one machine, CUDA, cuBLAS and NCCL. Built here for compute
capability 6.1 and 7.5.

```
make                                    # build/ddp_test and build/ddp_bench
./build/ddp_test                        # 52 checks on 4 GPUs; non-zero exit on failure
./build/ddp_bench --out results/<name>  # allreduce.csv and training.csv
```

On a Slurm cluster, `jobs/slurm.sh` builds on the node, runs the tests (and stops if they
fail), then the benchmark:

```
sbatch -A <account> -p <partition> -C 2080ti -o logs/%x-%j.out \
       --export=ALL,CUDA_MODULE=<cuda module> jobs/slurm.sh
```

Report and charts: `.venv/bin/python analysis/report.py` (after
`uv venv && uv pip install matplotlib pytest`), then `.venv/bin/python -m pytest` for its test.

## Results

Four GeForce RTX 2080 Ti in one node, CUDA 12.6, NCCL 2.26.5. The driver reports no peer
access between any pair, so NCCL moves data through shared host memory and
`cudaMemcpyPeerAsync` stages each copy through the host. GPUs 0 and 1 share one PCIe host
bridge and GPUs 2 and 3 another (`results/rtx2080ti_x4/topology.txt`). Times are medians
of repeated runs after a warm-up, and `results/summary.md` has every row.

### All-reduce

Bus bandwidth here is bytes x 2 (n - 1) / n / time, the traffic each link carries in a
ring. That's the convention NVIDIA's nccl-tests use, and it makes numbers comparable
across GPU counts.

| 256 MB, bus GB/s | naive | ring | NCCL |
|---|---|---|---|
| 2 GPUs | 2.88 | 5.49 | 6.64 |
| 3 GPUs | 1.90 | 5.26 | 6.37 |
| 4 GPUs | 1.42 | 5.28 | 5.36 |

| 4 GPUs | naive | ring | NCCL |
|---|---|---|---|
| 4 KB | 0.072 ms | 0.246 ms | 0.050 ms |
| 256 KB | 0.308 | 0.281 | 0.106 |
| 1 MB | 0.944 | 0.446 | 0.226 |
| 16 MB | 17.7 | 4.79 | 4.83 |
| 256 MB | 284 | 76.3 | 75.1 |

![all-reduce bus bandwidth against message size](figures/allreduce.png)

Naive bus bandwidth times n stays at about 5.7 GB/s (5.76, 5.70 and 5.68 on 2, 3 and 4
GPUs). That's the speed of one host-staged peer copy, and the naive scheme does all
2 (n - 1) of them in series. It's also close to doing the two halves of the copy one after
the other: `gpu-microbench` measured pinned copies on this card at 11.7 GB/s host to device
and 13.1 GB/s device to host, and back to back those give 1 / (1/11.7 + 1/13.1) = 6.2 GB/s.
The copies here reach 5.7.

For small messages the ring pays for latency. At 4 KB it takes 0.090, 0.154 and 0.246 ms on
2, 3 and 4 GPUs, for 2, 4 and 6 dependent steps, so about 40 us per step (a host-staged
copy, an add kernel and an event hand-off). It overtakes the naive scheme at 256 KB.

NCCL peaks at 7.0 GB/s around 1 MB on 4 GPUs, then settles at 5.2 to 5.4 GB/s from 16 MB
up, level with the ring. I haven't worked out why it drops. On 2 GPUs it keeps rising to
6.6 GB/s.

### Training

The MLP is 784 -> 2048 -> 2048 -> 2048 -> 10, which is 10,020,874 parameters and 40 MB of
fp32 gradients. Each GPU takes the same number of samples per step, so 4 GPUs do 4 times
the work of one, and speedup is samples per second against one GPU. Steps are the median
of 20.

| per GPU | 1 GPU | 4 GPUs naive | ring | NCCL | naive + overlap | ring + overlap | NCCL + overlap |
|---|---|---|---|---|---|---|---|
| 128 | 0.93 ms | 43.58 ms | 12.56 | 12.22 | 43.36 | 12.36 | 11.57 |
| 512 | 2.69 | 45.51 | 13.96 | 13.15 | 44.70 | 12.97 | 12.51 |
| 2048 | 10.01 | 52.83 | 20.41 | 19.30 | 50.30 | 17.71 | 16.97 |
| speedup at 2048 | 1.00x | 0.76x | 1.96x | 2.07x | 0.80x | 2.26x | 2.36x |

![training speedup on 4 GPUs](figures/training.png)

Interpolating the all-reduce measurements, a 40 MB all-reduce on 4 GPUs takes 42.2 ms
naive, 11.5 ms ring and 11.3 ms NCCL. Adding that to one GPU's step time predicts the
steps without overlap pretty well:

| per GPU | naive predicted / measured | ring | NCCL |
|---|---|---|---|
| 128 | 43.2 / 43.6 ms | 12.4 / 12.6 | 12.3 / 12.2 |
| 512 | 44.9 / 45.5 | 14.2 / 14.0 | 14.0 / 13.2 |
| 2048 | 52.2 / 52.8 | 21.5 / 20.4 | 21.4 / 19.3 |

Four GPUs do 4 x compute in compute + all-reduce, so they come out ahead once
3 x compute > all-reduce. Here that means more than 3.8 ms of compute per step, somewhere
between 512 and 2048 samples per GPU for this model. With the naive all-reduce it would
take 14 ms, more than 2048 samples per GPU.

Overlap only hides part of the backward pass. Backward does about twice the arithmetic of
forward, so it's roughly 6 to 7 ms of the 10 ms step at 2048 per GPU, and overlap saves 2.3
to 2.7 ms of it. The first layer's gradient (1.6 million parameters, 16% of the total)
only exists once the backward pass is over, so that part can never be hidden. The
reduction also competes with the backward pass for the GPU, since NCCL's reduction kernels
and my add kernels run on the same SMs.

At 5.3 GB/s between cards, the 40 MB gradient costs 11 ms on every step whatever the
batch, and on this machine that decides how far training scales.

## Tests

`build/ddp_test` runs on every GPU the job has (52 checks with 4):

- Exact all-reduce. Integer-valued floats make the sum exact, so every GPU's result has to
  equal the CPU's bit for bit. Sizes 1, 3, 1,000 and 2^20 + 7 (not divisible by the GPU
  count), on 2, 3 and 4 GPUs, for all three algorithms.
- Buffers reused straight away. Right after the all-reduce each GPU copies its result out
  and overwrites its buffer on its own stream, as the next training step does, and all
  results still have to be exact (16 MB buffers, 5 repeats).
- Same as one GPU. A 784 -> 256 -> 256 -> 10 model, global batch 512, 5 steps. Every
  algorithm, with and without overlap, has to match the single-GPU run to 1e-5 of the
  largest weight with identical copies. Observed: 3.3e-8 to 6.7e-8.
- The loss falls to below half in 200 steps (3.03 to 1.21).

The buffer-reuse test is there because of a real bug. The first 2-GPU run failed one
training case, naive without overlap: the two copies differed, and GPU 0's weights were 5%
of the largest weight away from the single-GPU run. GPU 0's update only waited for its own
communication stream. So it could start the next step's backward pass and overwrite its
gradient buffer while GPU 1 was still copying the sum out of it. Each hand-written
all-reduce now ends with every communication stream waiting for every other. With that
barrier taken out, the new test fails for the naive scheme on 2 GPUs and the training test
fails like before; with it, both pass. The ring has the same hazard in principle (GPU i + 1
reads GPU i's buffer in the last step), but it didn't show up in that run.

## What it doesn't do

- One process drives all the GPUs. PyTorch's DistributedDataParallel and Horovod run one
  process per GPU and work across machines, while this is single-node only.
- These cards have no peer-to-peer or NVLink, so all three algorithms go through host
  memory. GPUs with direct links would give very different absolute numbers and a
  different balance between compute and communication. I haven't measured that.
- Buckets are fixed at one per layer. DDP sizes its buckets (25 MB by default) and starts
  reducing one as soon as all its gradients are ready.
- fp32 gradients only. No compression, gradient accumulation or mixed precision.
- The ring order is 0, 1, 2, 3, which crosses between the two host bridges twice. I didn't
  try other orders.

## References

- P. Patarasuk, X. Yuan, "Bandwidth optimal all-reduce algorithms for clusters of
  workstations", Journal of Parallel and Distributed Computing 69(2), 2009.
- A. Sergeev, M. Del Balso, "Horovod: fast and easy distributed deep learning in
  TensorFlow", 2018. https://arxiv.org/abs/1802.05799
- S. Li et al., "PyTorch Distributed: Experiences on Accelerating Data Parallel Training",
  VLDB 2020. https://arxiv.org/abs/2006.15704
- NVIDIA nccl-tests, performance notes (bus bandwidth).
  https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md
