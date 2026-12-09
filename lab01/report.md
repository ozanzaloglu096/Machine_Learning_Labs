# Lab 1: Environment and first system measurements

## Goal
Set up a reproducible environment, train two baselines and decide where each could be deployed.

## Method
Breast Cancer Wisconsin, 70/30 stratified split, seed 42. Training time is the median of 5 runs after 1 warm-up. Inference is the median of 100 single-sample predictions. Memory is the peak RSS of the whole Python process, sampled every millisecond.

The manual's exact package versions conflict (`mlflow` and `pyarrow`), so the lab ran on Python 3.9.6. See `results/versions.txt`.

## Results

| Model | Test accuracy | Training | Inference | Size | Peak memory, training | Peak memory, inference |
|---|---|---|---|---|---|---|
| Logistic regression | 0.9415 | 0.0498 s | 0.046 ms | 1,103 B (1.08 KB) | 305.1 MB | 305.1 MB |
| Random forest | 0.9357 | 0.0789 s | 2.560 ms | 290,905 B (284.09 KB) | 305.8 MB | 306.0 MB |

**Deployment fit, using the measured memory**

| Model | Cloud | Edge | Mobile | TinyML |
|---|---|---|---|---|
| Logistic regression | yes | yes | no: memory | no: memory |
| Random forest | yes | yes | no: memory | no: memory and size |

Cloud offers at least 1 GB and Edge up to 1024 MB, so a 305 MB process fits both. It is above the 256 MB Mobile limit. Almost all of this memory is Python and its libraries, not the models: the two models differ by about 1 MB. Logistic regression is only 31 numbers, so rewritten in C it should fit a microcontroller. That was not measured. The forest would still fail TinyML because 284 KB is over the 100 KB size limit.

Logistic regression reached the 1000-iteration limit because the features are not scaled. The settings were kept as the manual specifies.

## Conclusions
1. The simpler model is the better choice here: similar accuracy (one test sample apart), about 55 times faster and 264 times smaller.
2. Latency is not the limit on any tier. Memory is.
3. Process memory mostly measures the runtime, so the same model can fit or fail a tier depending on how it is deployed.
