# Lab 8: Quantization and export

## Goal
Quantize the Lab 7 models, export to ONNX and choose a variant for each platform.

## Method
Manual quantization is symmetric with zero-point 0 and scale max|W| / (2^(bits−1) − 1). Dynamic and static quantization use the `qnnpack` backend because the machine is an Apple M2. Static calibration used 500 random training images. "Pruned" is the model with 50% of filters removed, and "distilled" is the distilled student.

## Results
**Manual quantization.** Accuracy is with only that layer quantized; the original is 91.09%.

| Tensor | Bits | MSE per tensor | MSE per channel | Accuracy per tensor | Accuracy per channel |
|---|---|---|---|---|---|
| conv2 | 8 | 8.0e-7 | 3.2e-7 | 91.09 | 91.10 |
| conv2 | 4 | 2.6e-4 | 1.0e-4 | 90.70 | 91.05 |
| conv2 | 2 | 4.4e-3 | 3.4e-3 | 46.83 | 70.86 |
| fc1 | 8 | 6.3e-7 | 1.5e-7 | 91.10 | 91.10 |
| fc1 | 4 | 1.8e-4 | 4.8e-5 | 91.02 | 91.14 |
| fc1 | 2 | 9.6e-4 | 8.3e-4 | 43.41 | 79.57 |

Per-channel scaling always has a lower error, because one large weight no longer sets the scale for every filter.

**Calibration data**

| Calibration images | Accuracy of the static int8 model |
|---|---|
| 500 random training images | 91.17 |
| 500 sandals only | 91.23 |
| 500 random images at 25% contrast | **67.86** |

Calibration sets the range of each activation. If the images do not cover the real range, larger values are clipped. The low-contrast images show this clearly. The sandal images did no harm, so what matters here is covering the value range rather than every class. A random sample is the safe way to get both.

**ONNX.** Over 10,000 test images the largest output difference is 1.2e-5 (limit 1e-4) and accuracy is the same, 91.09%.

| Runtime | Batch 1 | Batch 128 |
|---|---|---|
| PyTorch | 0.191 ms | 9.31 ms |
| ONNX Runtime | 0.067 ms | 5.84 ms |

**All variants**

| Variant | Accuracy | Size | Batch 1 | Batch 128 |
|---|---|---|---|---|
| Baseline | 91.09 | 4,010 KB | 0.195 ms | 9.46 ms |
| Pruned | 91.67 | 1,996 KB | 0.148 ms | 4.40 ms |
| Distilled | 89.99 | 417 KB | 0.142 ms | 4.07 ms |
| Dynamic quant | 91.12 | 1,062 KB | 0.295 ms | 9.64 ms |
| Static quant | 91.17 | 1,009 KB | 0.293 ms | 6.83 ms |
| Pruned + quant | **91.72** | 506 KB | 0.205 ms | **2.95 ms** |
| Distilled + quant | 89.94 | **110 KB** | 0.189 ms | 3.79 ms |

![Variants](results/variants.png)

The pruned models had 3 extra training epochs, which explains why they beat the baseline. With one image, int8 is slower than float: the network is so small that quantization overhead outweighs the cheaper arithmetic. With 128 images static int8 is faster.

**Deployment choice**

| Platform | Choice | Reason |
|---|---|---|
| Cloud | Pruned + quant | Fastest for batches. On Intel/AMD it must be rebuilt and measured with `fbgemm` |
| Edge | Pruned | Fastest single image above 91%, and 2 MB is well under 50 MB |
| Mobile | Pruned + quant | 506 KB download, 0.2 ms, no accuracy loss |
| TinyML | None yet | The smallest model is 110 KB and the limit is 100 KB. A slightly smaller student is needed |

The project milestone (data pipeline, trained baseline, `metrics.json`) is in [`project/`](../project/README.md).

## Conclusions
1. 8 bits are enough. Accuracy did not drop and files became about 4 times smaller. At 2 bits the model breaks.
2. Quantization does not guarantee speed. It slowed single-image inference here and only helped with large batches.
3. Pruning and quantization work well together: 8 times smaller than the baseline with no accuracy loss.
