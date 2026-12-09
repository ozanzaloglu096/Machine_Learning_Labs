# Lab 2: A neural network from scratch

## Goal
Build and train a two-hidden-layer network in NumPy and prove that the gradients are correct.

## Method
Digits dataset, inputs divided by 16, one-hot labels, 70/30 stratified split, seed 42. Network: 64 → W → ReLU → W → ReLU → 10 → softmax, with W = 16 and 64. Training: mini-batches of 32, 50 epochs.

| | W1 | W2 | W3 | Biases |
|---|---|---|---|---|
| Shape | (64, W) | (W, W) | (W, 10) | (W), (W), (10) |

**Gradients by the chain rule** (batch size m, ⊙ is element-wise):

- δ3 = (p − y) / m, dW3 = a2ᵀ δ3
- δ2 = (δ3 W3ᵀ) ⊙ [a2 > 0], dW2 = a1ᵀ δ2
- δ1 = (δ2 W2ᵀ) ⊙ [a1 > 0], dW1 = Xᵀ δ1
- Each bias gradient is the column sum of its δ.

N(0, 0.01) can mean a standard deviation of 0.01 or a variance of 0.01 (standard deviation 0.1). Both were trained.

## Results
**Sanity checks:** output shape (32, 10), rows sum to 1 within 3.3e-16, untrained loss 2.3026 = ln(10).

**Gradient check:** 10 of 10 weights pass. The largest relative error is 9.7e-8 and the limit is 1e-6. The check uses the 0.1 initialisation and skips weights whose gradient is exactly zero, such as those on always-blank pixels. Details are in `results/gradient_check.csv`.

**Test accuracy after 50 epochs**

| Initial std | Width | lr 0.001 | lr 0.01 | lr 0.1 |
|---|---|---|---|---|
| 0.01 | 16 | 0.1019 | 0.1019 | 0.3259 |
| 0.01 | 64 | 0.1019 | 0.1019 | 0.9389 |
| 0.1 | 16 | 0.1778 | 0.6556 | 0.9648 |
| 0.1 | 64 | 0.3574 | 0.9130 | **0.9685** |

![Loss curves](results/loss_curves.png)

**Timing, batch 32, median of 100 runs**

| Width | Forward | Backward |
|---|---|---|
| 16 | 0.0165 ms | 0.0174 ms |
| 64 | 0.0237 ms | 0.0281 ms |

The backward pass is slower, by 5% and 19%. The forward pass has three matrix multiplications. The backward pass has five: three for the weight gradients and two to carry the error back. The gap is smaller than 5/3 because the matrices are tiny, so fixed NumPy call costs are a large part of both times.

## Conclusions
1. Initialisation mattered as much as the learning rate. With std 0.01 the signal shrinks at every layer, and most runs never left the starting loss of ln(10).
2. A learning rate of 0.1 was best in every setting. The wider network learned faster, but with good initialisation width 16 almost caught up.
3. Cost follows matrix multiplication. Backward needs more of it, and the gap grows with width.
