# Project: compact Fashion-MNIST classifier

**Ozan Zaloglu, 79789**

Status: baseline milestone (Lab 8). See the [proposal](proposal.md).

`python project/src/train_baseline.py` validates the data, trains the baseline and writes `results/metrics.json`.

| Metric | Baseline | Limit |
|---|---|---|
| Test accuracy | 91.09% | |
| Size | 3.92 MB | 5 MB |
| Latency, one image | 0.20 ms | 50 ms |

**Data check:** 55,000 / 5,000 / 10,000 images, no missing values, all labels valid, and no test image appears in the training set. Hashes are in `results/data_validation.json`.
