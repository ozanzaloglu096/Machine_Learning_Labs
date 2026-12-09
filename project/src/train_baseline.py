"""Project baseline: Fashion-MNIST data pipeline, training and metrics.json. Run: python project/src/train_baseline.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import hashlib
import json

import torch

from common.models import FlexCNN
from common.utils import accuracy, fit, latency, load_fashion, n_params, set_seed, state_kb

RES = Path(__file__).resolve().parents[1] / "results"


def validate(data):
    """Same idea as Lab 4: check, report, never drop silently."""
    rep = {}
    for split, (x, y) in data.items():
        rep[split] = {"rows": len(x), "shape_ok": tuple(x.shape[1:]) == (1, 28, 28), "labels_ok": bool(((y >= 0) & (y <= 9)).all()),
                      "nan_values": int(torch.isnan(x).sum()), "class_counts": torch.bincount(y, minlength=10).tolist(),
                      "sha256": hashlib.sha256(x.numpy().tobytes() + y.numpy().tobytes()).hexdigest()}
    train = {hashlib.md5(i.numpy().tobytes()).digest() for i in data["train"][0]}
    rep["test_images_also_in_train"] = sum(hashlib.md5(i.numpy().tobytes()).digest() in train for i in data["test"][0])
    return rep


def main():
    set_seed()
    RES.mkdir(exist_ok=True)
    data = load_fashion()
    (RES / "data_validation.json").write_text(json.dumps(validate(data), indent=2))
    model = FlexCNN(32, 64, 320)
    hist = fit(model, data, 5, log="project baseline")
    torch.save(model.state_dict(), RES / "baseline.pt")
    met = {"model": "FlexCNN 32-64-320", "params": n_params(model), "test_accuracy": accuracy(model, *data["test"]), "val_accuracy": hist[-1]["val_acc"],
           "size_mb": state_kb(model) / 1024, "latency_b1_ms": latency(model), "limits": {"latency_ms": 50, "size_mb": 5}}
    met["meets_limits"] = met["latency_b1_ms"] <= 50 and met["size_mb"] <= 5
    (RES / "metrics.json").write_text(json.dumps(met, indent=2))
    print(json.dumps(met, indent=2))


if __name__ == "__main__":
    main()
