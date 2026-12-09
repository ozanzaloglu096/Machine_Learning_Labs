"""Lab 8: manual quantization, dynamic/static quantization and ONNX export. Needs the Lab 7 checkpoints."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import copy
import inspect
import platform
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch
import torch.ao.quantization as tq

from common.models import FlexCNN
from common.utils import ROOT, SEED, accuracy, latency, load_fashion, median_ms, set_seed, state_kb, write_versions

warnings.filterwarnings("ignore")
RES = Path(__file__).resolve().parents[1] / "results"


def load(name):
    c = torch.load(ROOT / "lab07" / "checkpoints" / f"{name}.pt", weights_only=False)
    m = FlexCNN(*c["widths"])
    m.load_state_dict(c["state"])
    return m.eval()


def fake_quant(w, bits, per_channel):
    """Symmetric quantization with zero-point 0: scale = max|W| / (2^(bits-1) - 1)."""
    q = 2 ** (bits - 1) - 1
    peak = w.abs().amax(dim=tuple(range(1, w.dim())), keepdim=True) if per_channel else w.abs().max()
    scale = peak.clamp(min=1e-12) / q
    codes = torch.clamp(torch.round(w / scale), -q, q).to(torch.int8)
    return codes.float() * scale


def manual(model, data):
    rows = []
    for layer in ("conv2", "fc1"):
        w = getattr(model, layer).weight.detach()
        for bits in (8, 4, 2):
            for pc in (False, True):
                r = fake_quant(w, bits, pc)
                m = copy.deepcopy(model)
                getattr(m, layer).weight.data = r
                mse = ((w - r) ** 2).mean().item()
                rows.append({"tensor": layer, "bits": bits, "scaling": "per-channel" if pc else "per-tensor", "mse": mse,
                             "sqnr_db": 10 * np.log10((w ** 2).mean().item() / mse), "test_acc_this_layer_only": accuracy(m, *data["test"])})
    df = pd.DataFrame(rows)
    df.to_csv(RES / "manual_quantization.csv", index=False)
    print(df.to_string())


def dynamic_q(m):
    return tq.quantize_dynamic(copy.deepcopy(m), {torch.nn.Linear}, dtype=torch.qint8)


def static_q(m, calib, engine):
    f = tq.fuse_modules(copy.deepcopy(m).eval(), [["conv1", "relu1"], ["conv2", "relu2"], ["fc1", "relu3"]])
    w = tq.QuantWrapper(f).eval()
    w.qconfig = tq.get_default_qconfig(engine)
    tq.prepare(w, inplace=True)
    with torch.no_grad():
        for xb in calib.split(50):
            w(xb)
    return tq.convert(w, inplace=False)


def export_onnx(m, data):
    path = RES / "baseline.onnx"
    kw = {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}
    torch.onnx.export(m, (torch.randn(1, 1, 28, 28),), str(path), input_names=["image"], output_names=["logits"],
                      dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17, **kw)
    onnx.checker.check_model(onnx.load(str(path)))
    s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    x = data["test"][0]
    with torch.no_grad():
        ref = torch.cat([m(b) for b in x.split(500)]).numpy()
    got = np.concatenate([s.run(None, {"image": b.numpy()})[0] for b in x.split(500)])
    diff = float(np.abs(ref - got).max())
    one, many = x[:1].numpy(), x[:128].numpy()
    res = {"max_abs_difference_10k_images": diff, "within_1e-4": diff < 1e-4, "onnx_test_acc": float((got.argmax(1) == data["test"][1].numpy()).mean()),
           "onnx_size_kb": path.stat().st_size / 1024, "pytorch_b1_ms": latency(m), "onnxruntime_b1_ms": median_ms(lambda: s.run(None, {"image": one}), 100, 10),
           "pytorch_b128_ms": latency(m, 128, 20), "onnxruntime_b128_ms": median_ms(lambda: s.run(None, {"image": many}), 20, 5)}
    pd.Series(res).to_csv(RES / "onnx_validation.csv", header=["value"], index_label="metric")
    print(pd.Series(res).to_string())
    if diff >= 1e-4:
        print("WARNING: ONNX output differs by more than 1e-4")


def main():
    set_seed()
    write_versions(RES)
    engine = "qnnpack" if platform.machine() in ("arm64", "aarch64") else "fbgemm"
    torch.backends.quantized.engine = engine
    (RES / "backend.txt").write_text(f"machine: {platform.machine()}\nbackend: {engine}\nsupported: {torch.backends.quantized.supported_engines}\n")
    data = load_fashion()
    pick = torch.randperm(55000, generator=torch.Generator().manual_seed(SEED))[:500]
    calib = data["train"][0][pick]
    base, pruned, dist = load("baseline"), load("structured50"), load("student_distilled")
    manual(base, data)
    export_onnx(base, data)

    variants = {"baseline": base, "pruned": pruned, "distilled": dist, "dynamic quant": dynamic_q(base), "static quant": static_q(base, calib, engine),
                "pruned + quant": static_q(pruned, calib, engine), "distilled + quant": static_q(dist, calib, engine)}
    rows = [{"variant": n, "test_acc": accuracy(m, *data["test"]), "size_kb": state_kb(m), "latency_b1_ms": latency(m, 1, 200), "latency_b128_ms": latency(m, 128, 20)}
            for n, m in variants.items()]
    # Same network calibrated on unrepresentative images (one class only), to show why calibration data matters.
    cls = data["train"][0][data["train"][1] == 5][:500]
    extra = [{"calibration": n, "test_acc": accuracy(static_q(base, c, engine), *data["test"])}
             for n, c in (("500 random training images", calib), ("500 sandals only", cls), ("500 random images at 25% contrast", calib * 0.25))]
    pd.DataFrame(extra).to_csv(RES / "calibration.csv", index=False)
    df = pd.DataFrame(rows).round(4)
    df.to_csv(RES / "variants.csv", index=False)
    print(df.to_string(), "\n", pd.DataFrame(extra).to_string())

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    for a, c, lab in zip(ax, ("latency_b1_ms", "size_kb"), ("Latency, batch 1 (ms)", "Size on disk (KB, log scale)")):
        for i, r in df.iterrows():
            a.scatter(r[c], 100 * r["test_acc"], s=80, marker="osD^vP*"[i], label=r["variant"])
        a.set(xlabel=lab)
        a.grid(alpha=0.3)
    ax[1].set_xscale("log")
    ax[0].set_ylabel("Test accuracy (%)")
    ax[1].legend(fontsize=8, bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(RES / "variants.png", dpi=150)


if __name__ == "__main__":
    main()
