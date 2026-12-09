# Lab 6: Training pipelines

## Goal
Turn the best Lab 3 model into a configurable, tracked training pipeline and find its bottlenecks.

## Method
The model is the Lab 3 CNN (20,490 parameters). `train.py` reads one YAML file, saves a checkpoint every epoch and logs parameters, metrics and artifacts to MLflow. All 15 runs are exported to `results/mlflow_runs.csv`. The profiling and worker studies use the real torchvision `DataLoader`. The other studies keep the data in memory. Each training run has its own process, so peak memory is separate.

## Results
**One epoch, by stage**

| Stage | Full epoch, timed | Share | Share in torch.profiler (50 steps) |
|---|---|---|---|
| Data loading | 2.29 s | 21.6% | 25.1% |
| Forward | 1.85 s | 17.5% | 16.5% |
| Backward | 6.35 s | **59.8%** | 57.3% |
| Optimizer | 0.12 s | 1.2% | 1.1% |

torch.profiler covered 50 steps because recording every image transform of a full epoch would create a huge trace. Both methods agree. Convolution backward alone is 51% of the profiled time.

**DataLoader workers**

| Workers | First batch | Loading only | Training epoch | Waiting for data |
|---|---|---|---|---|
| 0 | 0.01 s | 2.23 s | **10.58 s** | 2.28 s |
| 1 | 2.21 s | 4.71 s | 10.72 s | 0.80 s |
| 2 | 2.12 s | 4.04 s | 11.76 s | 0.85 s |
| 4 | 4.07 s | 5.59 s | 13.86 s | 0.94 s |
| 8 | 8.30 s | 10.10 s | 18.34 s | 1.25 s |

![Workers](results/num_workers.png)

The bottleneck is computation, not loading. Workers do cut the waiting time, but macOS starts each one as a new Python process, and that costs more than it saves on an epoch this short.

**Batch size, 5 epochs, Adam, lr 1e-3**

| Batch | Samples/s | Peak memory | Test accuracy |
|---|---|---|---|
| 32 | 5,991 | 867 MB | **0.9045** |
| 64 | 6,360 | 733 MB | 0.8989 |
| 128 | 6,542 | 822 MB | 0.8961 |
| 256 | 6,700 | 832 MB | 0.8879 |
| 512 | 6,785 | 995 MB | 0.8782 |

Memory does not rise steadily because the in-memory dataset dominates it.

**Schedules and optimizers, 10 epochs**

| Optimizer and schedule | Test accuracy | Final validation loss |
|---|---|---|
| SGD + momentum, constant | 0.9022 | 0.2750 |
| SGD + momentum, StepLR | 0.9139 | 0.2418 |
| SGD + momentum, CosineAnnealingLR | **0.9143** | **0.2359** |
| SGD + momentum, ReduceLROnPlateau | 0.9022 | 0.2750 |
| Adam, constant | 0.9046 | 0.2487 |

![Schedules](results/schedules_optimizers.png)

SGD used lr 0.05 and momentum 0.9. ReduceLROnPlateau equals the constant run because validation loss never failed to improve for two epochs in a row, so the rate was never reduced.

**Gradient accumulation**

| Run | Test accuracy | Validation loss |
|---|---|---|
| Batch 256 | 0.8879 | 0.3056 |
| Batch 64 × 4 | 0.8870 | 0.3060 |

The training curves overlap. Small differences remain because floating-point sums are done in a different order.

**Resume.** Training was stopped after epoch 3 and resumed to epoch 6. The loss in epochs 4–6 is identical to the uninterrupted run. The checkpoint stores model, optimizer, scheduler and random state, and the shuffle order depends only on the epoch number.

![Resume](results/resume.png)

The [project proposal](../project/proposal.md) is in the project folder.

## Conclusions
1. Measure before optimising. Adding workers looked like an obvious improvement, but backward convolution was the bottleneck and workers made epochs slower.
2. Bigger batches gave only 13% more throughput but cost 2.6 points of accuracy at the same learning rate and number of epochs, because the model gets fewer updates.
3. The schedule mattered more than the optimizer. With a constant rate SGD and Adam were close, while lowering the SGD rate added about 1.2 points.
