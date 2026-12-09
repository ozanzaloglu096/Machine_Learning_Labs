# Lab 3: Architectures and their costs

## Goal
Compare an MLP, a CNN and a small attention model on accuracy, parameters, FLOPs and latency.

## Method
Fashion-MNIST, normalised with (0.2860, 0.3530), split 55k/5k/10k. Each model trained for 5 epochs with Adam, lr 1e-3, batch 128, seed 42. Latency is the median of 100 runs (batch 1) or 20 runs (batch 128) on an Apple M2 CPU.

## Results

| Model | Parameters | Hand FLOPs | thop FLOPs (2 × MACs) | Gap | Batch 1 | Batch 128 | Test accuracy |
|---|---|---|---|---|---|---|---|
| MLP | 235,146 | 469,504 | 469,504 | 0% | 0.029 ms | 0.134 ms | 0.8804 |
| CNN | 20,490 | 2,063,488 | 2,063,488 | 0% | 0.134 ms | 4.185 ms | **0.8961** |
| Attention | 70,794 | 2,329,856 | 1,182,976 | −49% | 0.297 ms | 4.571 ms | 0.8417 |

The manual aims for 100k–150k parameters, but the layer sizes it specifies give the counts above. The specified layers were kept.

**One layer of each type, by hand**

| Layer | Formula | FLOPs |
|---|---|---|
| Linear 784→256 | 2 × 784 × 256 | 401,408 |
| Conv 16→32 on 14×14 | 2 × 3 × 3 × 16 × 32 × 14 × 14 | 1,806,336 |
| Attention, QKV projections | 2 × 16 × 64 × 3 × 64 | 393,216 |
| Attention, scores | 2 × 16² × 64 | 32,768 |
| Attention, weighted sum | 2 × 16² × 64 | 32,768 |
| Attention, output projection | 2 × 16 × 64 × 64 | 131,072 |

**Why thop disagrees on attention.** thop counts supported modules such as `Linear` and `Conv2d`. PyTorch's `MultiheadAttention` does its work in a functional call that thop cannot see, so 1,179,648 FLOPs are missing. thop also adds 32,768 for LayerNorm, which the hand count leaves out. Together these explain the whole gap.

![Trade-offs](results/tradeoff_plots.png)

**Access patterns.** The MLP reads each weight once, in order, through one dense matrix multiplication, which the M2 runs very fast. It is 31 times faster than the CNN at batch 128 although it has only 4.4 times fewer FLOPs. The CNN reuses a few weights at every position, so its weights stay in cache, but it moves much larger activation maps and reads neighbourhoods instead of straight rows. Attention compares every patch with every other patch, and needs reshapes and softmax between small multiplications.

The attention model has no positional encoding, as the manual describes it. It sees the patches but not where they are, which probably explains part of its lower accuracy.

## Conclusions
1. The CNN is the most cost-effective for accuracy and memory: the best result with 11 times fewer parameters than the MLP.
2. If latency matters most, the MLP wins. It loses 1.6 points of accuracy but is 4.6 times faster on one image.
3. FLOPs alone do not predict speed. Memory access and how well the hardware supports the operation matter as much.
