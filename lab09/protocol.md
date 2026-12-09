# Benchmark protocol

Written before any Lab 9 measurement was taken.

| Item | Choice |
|---|---|
| Workload | Single-sample inference, 28×28 input, Fashion-MNIST CNN from Lab 3 (20,490 parameters) |
| System | Student's MacBook Pro, CPU only. CPU model and library versions are saved in `results/versions.txt` |
| Metrics | Latency p50, p95, p99; throughput in images per second |
| Warm-up | 10 runs, recorded but excluded from the percentiles |
| Repetitions | 100 (roofline: 10–50 because each run is long) |
| Seed | 42 |
| Timer | `time.perf_counter`, model call only, gradients off |
| Controlled conditions | Laptop plugged in, other apps closed, sleep disabled with `caffeinate` |
| Runtime comparison | Same input and thread count, 10 alternating rounds of 100 runs |
| Decision rule | A difference counts only if the two ranges of round medians do not overlap |
| Accuracy check | Lab 8 checks that an ONNX export gives the same outputs as PyTorch |
