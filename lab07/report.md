# Lab 7: Pruning and distillation

## Goal
Shrink an oversized CNN and check what really gets smaller, faster or both.

## Method
Baseline: conv 32 → conv 64 → dense 320 → 10, with 1,025,866 parameters, trained for 5 epochs. Each pruned model was fine-tuned for 3 epochs, with the mask fixed for unstructured pruning. The 0% model got the same 3 epochs, so it is the fair reference. Structured pruning builds a smaller network from the filters with the largest L2 norm. The student has 105,866 parameters and was trained with T = 4 and alpha = 0.5 on three seeds.

## Results
**Baseline:** 91.09% accuracy, 4,010 KB, 0.20 ms. After 3 more epochs: 92.21%.

**Unstructured pruning**

| Sparsity | Global, before → after | Per layer, before → after | Dense file | Sparse (CSR) file | Latency, global |
|---|---|---|---|---|---|
| 0% | 91.09 → 92.21 | 91.09 → 92.21 | 4,010 KB | 8,020 KB | 0.202 ms |
| 25% | 91.10 → 92.39 | 89.25 → 92.13 | 4,010 KB | 6,017 KB | 0.212 ms |
| 50% | 90.89 → 92.35 | 77.88 → 91.70 | 4,010 KB | 4,014 KB | 0.205 ms |
| 75% | 90.30 → 91.96 | 43.49 → 91.49 | 4,010 KB | 2,011 KB | 0.213 ms |
| 90% | 83.43 → 91.99 | 26.97 → 89.96 | 4,010 KB | 809 KB | 0.233 ms |
| 95% | 69.83 → 91.77 | 21.63 → 85.98 | 4,010 KB | 409 KB | 0.237 ms |

**Structured pruning**

| Filters removed | Parameters | Before → after | Size | Batch 1 | Batch 128 |
|---|---|---|---|---|---|
| 10% | 928,456 | 90.33 → 92.12 | 3,630 KB | 0.203 ms | 8.78 ms |
| 25% | 766,826 | 88.58 → 92.07 | 2,999 KB | 0.373 ms | 7.56 ms |
| 50% | 510,090 | 82.44 → 91.67 | 1,996 KB | 0.158 ms | 5.24 ms |

![Sparsity curves](results/sparsity_curves.png)

**Latency.** Unstructured pruning gave no speedup. The zeros are still stored in a dense matrix, and the CPU kernel multiplies every entry, zero or not. Skipping scattered zeros would need index lookups and would break the vector instructions. Sparse storage also keeps a 4-byte index per weight, so it only saves space above about 50% sparsity. Removing whole filters leaves a smaller dense network, which really is faster. Batch-1 times under 1 ms are noisy: the 0.373 ms value does not fit the batch-128 trend and is treated as noise.

**Distillation**

| Seed | Plain student | Distilled student |
|---|---|---|
| 42 | 90.23 | 89.99 |
| 43 | 89.96 | 89.51 |
| 44 | 89.88 | 90.10 |
| **Mean** | **90.02** | **89.87** |

Both students have the same size (417 KB) and speed (about 0.15 ms). Distillation did not help. The difference is smaller than the variation between seeds. The teacher is only about 1 point better than the plain student, so it has little extra to teach, and 5 epochs is short.

**Summary by efficiency pillar**

| Model | Accuracy | Data: epochs | Model: non-zero parameters / size | Compute: MACs / latency | Energy: MAC estimate |
|---|---|---|---|---|---|
| Baseline | 91.09 | 5 | 1,025,866 / 4,010 KB | 4.85 M / 0.205 ms | 22.3 µJ |
| Unstructured 90% | 91.99 | 5 + 3 | 102,970 / 809 KB sparse | 4.85 M / 0.358 ms | 22.3 µJ |
| Structured 50% | 91.67 | 5 + 3 | 510,090 / 1,996 KB | 1.52 M / 0.149 ms | 7.0 µJ |
| Student, plain | 90.23 | 5 | 105,866 / 417 KB | 1.12 M / 0.140 ms | 5.1 µJ |
| Student, distilled | 89.99 | 5 + 5 for the teacher | 105,866 / 417 KB | 1.12 M / 0.141 ms | 5.1 µJ |

Latency here was measured again in one final pass, so it differs slightly from the tables above. Energy is an estimate of 4.6 pJ per 32-bit MAC (Horowitz, 2014, 45 nm). It ignores memory access, so only the comparison between models is meaningful.

## Conclusions
1. The network was far too large. With global pruning, 95% of the weights could go for a 0.4-point loss.
2. Smaller is not the same as faster. Unstructured pruning saved storage only, while structured pruning cut computation by 69% and latency with it.
3. Distillation is not automatically better. Here the plain student did just as well for less training. Structured pruning was the best balance.
