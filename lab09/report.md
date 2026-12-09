# Lab 9: Benchmarking and acceleration concepts

## Goal
Benchmark CNN inference under a fixed protocol and explain what limits its speed.

## Method
The [protocol](protocol.md) was written before measuring. The workload is the Lab 3 CNN on an Apple M2 CPU (4 performance + 4 efficiency cores), with 4 PyTorch threads by default.

## Results
**Single-image latency, 100 runs after 10 warm-up runs**

| First run (cold) | Second run | p50 | p95 | p99 | Throughput |
|---|---|---|---|---|---|
| 0.453 ms | 0.185 ms | 0.114 ms | 0.121 ms | 0.130 ms | 8,696 images/s |

![Latency](results/latency_histogram.png)

The first run is 4 times slower than the median because memory is allocated, kernels are set up and caches are empty. Latency had settled by the tenth run.

**Throughput**

| Batch | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|---|---|
| Images/s | 8,798 | 10,436 | 16,072 | 20,203 | 22,015 | 26,945 | 30,167 | 32,634 |

![Throughput](results/throughput.png)

Throughput never fully stops improving in this range, but the gains shrink. Going from 64 to 128 adds only 8% while each batch takes 85% longer. Batch 64 is a sensible stopping point.

**Threads, speedup over 1 thread** (8 is also the maximum on this machine)

| Threads | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| Batch 1 | 1.00 | 0.87 | 0.96 | 0.70 |
| Batch 128 | 1.00 | 1.66 | 2.48 | 2.61 |
| Ideal | 1 | 2 | 4 | 8 |

![Threads](results/thread_scaling.png)

One image is too little work to share, so threads only add overhead. For batch 128, scaling almost stops at 4 threads because the other 4 cores are slower efficiency cores.

**Roofline-style experiment**

| Workload | GFLOP/s | FLOP/byte | Class |
|---|---|---|---|
| Matmul 128 | 751 | 16 | memory-bound by the rule, see below |
| Matmul 256 | 1,095 | 32 | compute-bound |
| Matmul 512 | **1,373** | 64 | compute-bound |
| Matmul 1024 | 1,191 | 128 | compute-bound |
| Matmul 2048 | 941 | 256 | compute-bound |
| Element-wise add, 50M | 5.9 | 0.08 | memory-bound |
| CNN, batch 128 | 65 | 10.7 | memory-bound by the rule, see below |
| MLP, batch 128 | 439 | 34.5 | compute-bound |

![Roofline](results/roofline.png)

Measured bandwidth is 70.6 GB/s. The published maximum is 100 GB/s, and a study of M-series chips measured up to 78 GB/s from the M2 CPU [1]. Apple does not publish a CPU FLOP/s peak. The same study measured about 1,090 GFLOP/s for CPU matrix multiplication with Apple's Accelerate library [1], so the best result here, 1,373, is of the same order. The normal vector units alone give roughly 450 GFLOP/s (4 cores × 3.5 GHz × 32 FLOP per cycle), so the matrix coprocessor must be doing this work.

A workload is called compute-bound above 1,373 / 70.6 = 19.5 FLOP/byte. Two results need care:
- **Matmul 128** uses 192 KB, which fits in cache, so main-memory bandwidth does not really limit it. Call overhead is the likelier cause.
- **The CNN** reaches 65 GFLOP/s, far below the 759 that memory bandwidth would allow. Its real limit is the convolution kernel, which does not reach the speed of a large matrix multiplication.

**Energy and carbon (CodeCarbon, Poland grid)**

| Workload | Time | Energy | CO₂ |
|---|---|---|---|
| Training, 5 epochs | 42.3 s | 1,924 J (0.53 Wh) | 338 mg |
| One inference (average of 20,000) | 0.145 ms | 0.0066 J | 0.0012 mg |

About 290,000 inferences use as much energy as one training run. These are estimates: without administrator rights CodeCarbon cannot read the power sensors, so it assumed a constant 42.5 W for the CPU. The same study reports a range from a few watts to about 20 W across M-series chips [1], so the real figures are probably at least two times lower. The grid value is a yearly average, and making the laptop is not included.

**PyTorch against ONNX Runtime, 10 alternating rounds of 100 runs**

| Runtime | Median of rounds | Range of rounds | p95 |
|---|---|---|---|
| PyTorch | 0.1338 ms | 0.1295–0.1345 ms | 0.195 ms |
| ONNX Runtime | 0.0247 ms | 0.0246–0.0249 ms | 0.025 ms |

ONNX Runtime is 5.4 times faster. The ranges do not overlap and the gap (0.109 ms) is about 65 times the larger standard deviation between rounds (Mann–Whitney p = 0.0002), so it is clearly more than run-to-run variation. The result holds for this small model, one image and this machine.

## Conclusions
1. One timing is not enough. The first run was 4 times slower than normal, so warm-up and percentiles are necessary.
2. More batch or more threads help only up to a point: about batch 64 and 4 threads here. For one image, one thread is best.
3. Software can matter as much as hardware. On the same chip, changing only the runtime made inference 5.4 times faster.

## Reference
[1] *Apple vs. Oranges: Evaluating the Apple Silicon M-Series SoCs for HPC Performance and Efficiency*, 2025, [arXiv:2502.05317](https://arxiv.org/abs/2502.05317).
