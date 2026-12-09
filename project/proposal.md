# Project proposal

**Student:** Ozan Zaloglu · **ID:** 79789 · Individual project

**Problem.** Classify clothing photos into 10 categories on a device with little storage and no internet connection, for example a phone app that sorts second-hand clothes.

**Dataset.** Fashion-MNIST: 70,000 greyscale 28×28 images, 10 balanced classes, MIT license, from Zalando Research. Split 55k/5k/10k. Known limits: clean catalogue photos from one shop, so real phone photos would be harder.

**Success metric.** At least 91% test accuracy. Accuracy per class will also be reported, because shirts, T-shirts and pullovers look alike.

**Deployment constraints.** Latency ≤ 50 ms for one image on CPU, size ≤ 5 MB. Personal target: under 1 MB.

**Planned optimization.** Structured pruning followed by int8 static quantization, compared with the unpruned baseline.

**Plan**
1. Data pipeline and baseline CNN
2. Pruning and fine-tuning
3. Quantization and ONNX export
4. Benchmark, robustness check, data card and model card

**Main risk.** Compression may hurt the similar classes more than the average shows. Per-class accuracy will be checked after every step.
