# Lab 5: Frameworks and automatic differentiation

## Goal
Build a scalar autograd engine, check it against PyTorch, and measure execution modes and tensor layout.

## Method
A `Value` node stores its data, gradient, parents and local derivatives. Add, multiply, power, ReLU, sigmoid and log build the graph during the forward pass. The backward pass sorts the graph, sets the output gradient to 1 and visits nodes in reverse, adding to each parent's gradient.

The moons model is 2 → 8 (ReLU) → 1 (sigmoid) with BCE loss, 40 epochs, lr 0.5, batch 32. The engine and PyTorch used the same initial weights and batches. All timings are medians after warm-up.

## Results
**Engine against PyTorch**

| Check | Value |
|---|---|
| Largest gradient difference vs PyTorch | 0.0 |
| Largest gradient difference vs numerical | 6.7e-10 (limit 1e-6) |
| Two moons test accuracy, engine / PyTorch | 0.9967 / 0.9967 |
| Largest weight difference after training | 4.4e-15 |
| One epoch, engine / PyTorch | 71.8 ms / 1.86 ms (39× faster) |

**Execution modes** (median ms; speedup over eager)

| Model, batch | Eager | jit.trace | torch.compile | First compile |
|---|---|---|---|---|
| MLP, 1 | 0.042 | 0.024 (1.77×) | 0.044 (0.95×) | 5.4 s |
| MLP, 128 | 0.112 | 0.083 (1.35×) | 0.201 (0.56×) | 0.6 s |
| CNN, 1 | 0.139 | 0.102 (1.36×) | 0.107 (1.29×) | 1.0 s |
| CNN, 128 | 4.012 | 4.023 (1.00×) | 2.691 (1.49×) | 0.9 s |

**When compilation helps.** Tracing removes Python overhead, so it helps when each call is short. `torch.compile` can fuse operations, which paid off for the CNN at batch 128. It slowed the MLP, which is already mostly one fast matrix call. At batch 128 the CNN saves 1.3 ms per call, so the 0.9 s compile time is recovered after about 660 calls.

**PyTorch graph.** The CNN graph (`results/pytorch_graph.txt`) runs from `SumBackward0` back through `AddmmBackward0`, pooling, ReLU and convolution nodes to `AccumulateGrad` at each parameter. It is the same structure as the `Value` graph, with tensors instead of scalars.

**Non-contiguous tensors** (2000×2000, float32)

| View | Operation | Contiguous | Non-contiguous | Slowdown |
|---|---|---|---|---|
| Every 4th column, stride (8000, 4) | sum | 0.104 ms | 0.960 ms | 9.2× |
| | add | 0.916 ms | 1.694 ms | 1.9× |
| | flatten and copy | 0.608 ms | 1.443 ms | 2.4× |
| Transpose, stride (1, 2000) | sum | 0.104 ms | 0.115 ms | 1.1× |
| | add | 0.861 ms | 1.364 ms | 1.6× |
| | flatten and copy | 0.623 ms | 4.602 ms | 7.4× |

Summing a transpose costs almost nothing extra because PyTorch can walk it in memory order. Flattening cannot, since the output order is fixed.

## Conclusions
1. Autograd is the chain rule applied over a sorted graph. A few dozen lines give the same gradients as PyTorch.
2. PyTorch is faster because it does one operation on a whole tensor instead of creating a Python object for every number.
3. Compilation and memory layout both need measuring. `torch.compile` ranged from 0.56× to 1.49×, and a non-contiguous view from no real cost to 9× slower.
