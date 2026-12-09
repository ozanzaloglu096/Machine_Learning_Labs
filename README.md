# Machine Learning Labs

**Ozan Zaloglu, 79789** · Engineering of Artificial Intelligence, Vistula University

Textbook: V. J. Reddi, *Introduction to Machine Learning Systems*.

| Lab | Topic | Main result |
|---|---|---|
| [01](lab01/report.md) | Environment and first measurements | Logistic regression 94.15%, 1.08 KB, 0.046 ms per prediction |
| [02](lab02/report.md) | Neural network from scratch | Gradient check 10/10, best test accuracy 96.85% |
| [03](lab03/report.md) | Architectures and their costs | CNN: best accuracy (89.6%) with the fewest parameters |
| [04](lab04/report.md) | Data pipeline and quality | Leakage-free Adult pipeline with a data hash |
| [05](lab05/report.md) | Automatic differentiation | Own engine matches PyTorch gradients |
| [06](lab06/report.md) | Training pipelines | Backward pass is 60% of epoch time; resume is exact |
| [07](lab07/report.md) | Pruning and distillation | 95% of weights removed for a 0.4-point accuracy loss |
| [08](lab08/report.md) | Quantization and export | Pruned + int8: 91.7% accuracy in 506 KB |
| [09](lab09/report.md) | Benchmarking | ONNX Runtime 5.4× faster than PyTorch for one image |
| [Project](project/README.md) | Compact Fashion-MNIST classifier | Baseline: 91.1%, 3.9 MB, 0.20 ms |

## Run

```bash
bash run_all.sh          # everything, about 45 minutes on an Apple M2
bash run_all.sh lab04    # one lab
```

Data is downloaded to `data/`, which is not committed. Lab 8 needs the Lab 7 checkpoints, so run Lab 7 first.

## Environment

`requirements.txt` holds the versions from the manual. They cannot be installed together: `mlflow==2.14.1` needs `pyarrow<16`, but the manual pins `pyarrow==16.1.0`. The results here were produced with Python 3.9.6 and the versions in `requirements-used.txt`.
