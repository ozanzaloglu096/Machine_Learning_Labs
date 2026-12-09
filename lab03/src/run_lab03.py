"""Lab 3: cost and accuracy of an MLP, a CNN and a small Transformer on Fashion-MNIST."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import copy

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
from thop import profile
from torchinfo import summary

from common.models import AttentionModel, CNNModel, MLPModel
from common.utils import accuracy, fit, latency, load_fashion, set_seed, write_versions

RES = Path(__file__).resolve().parents[1] / "results"


def hand_flops():
    """FLOPs per image (1 multiply + 1 add = 2 FLOPs) from the Chapter 4 formulas. Biases, ReLU, norms ignored."""
    def lin(i, o, seq=1):
        return 2 * i * o * seq

    def conv(k, ci, co, h):
        return 2 * k * k * ci * co * h * h

    s, d, ff = 16, 64, 128
    layers = [
        ("MLP", "Linear 784-256", lin(784, 256)), ("MLP", "Linear 256-128", lin(256, 128)), ("MLP", "Linear 128-10", lin(128, 10)),
        ("CNN", "Conv 1-16, 28x28", conv(3, 1, 16, 28)), ("CNN", "Conv 16-32, 14x14", conv(3, 16, 32, 14)), ("CNN", "Linear 1568-10", lin(1568, 10)),
        ("Attention", "Patch projection 49-64", lin(49, d, s)),
        ("Attention", "QKV projections (x2 layers)", 2 * (2 * s * d * 3 * d)),
        ("Attention", "Attention scores QK^T (x2)", 2 * (2 * s * s * d)),
        ("Attention", "Weighted sum AV (x2)", 2 * (2 * s * s * d)),
        ("Attention", "Output projection (x2)", 2 * lin(d, d, s)),
        ("Attention", "Feed-forward 64-128-64 (x2)", 2 * (lin(d, ff, s) + lin(ff, d, s))),
        ("Attention", "Linear 64-10", lin(d, 10))]
    return pd.DataFrame(layers, columns=["model", "layer", "hand_flops"])


def main():
    set_seed()
    write_versions(RES)
    data = load_fashion()
    hand = hand_flops()
    hand.to_csv(RES / "hand_flops_per_layer.csv", index=False)
    totals = hand.groupby("model")["hand_flops"].sum()
    rows, curves, text = [], [], []
    for name, cls in (("MLP", MLPModel), ("CNN", CNNModel), ("Attention", AttentionModel)):
        set_seed()
        model = cls()
        info = summary(model, input_size=(1, 1, 28, 28), verbose=0)
        text.append(f"=== {name} ===\n{info}\n")
        macs, _ = profile(copy.deepcopy(model), inputs=(torch.randn(1, 1, 28, 28),), verbose=False)
        hist = fit(model, data, epochs=5, log=name)
        curves += [{"model": name, **h} for h in hist]
        torch.save(model.state_dict(), RES / f"{name.lower()}.pt")
        rows.append({"model": name, "params": info.total_params, "hand_flops": int(totals[name]), "thop_flops": int(2 * macs),
                     "thop_vs_hand_pct": round(100 * (2 * macs / totals[name] - 1), 1),
                     "latency_b1_ms": round(latency(model, 1, 100), 4), "latency_b128_ms": round(latency(model, 128, 20), 4),
                     "val_acc": round(hist[-1]["val_acc"], 4), "test_acc": round(accuracy(model, *data["test"]), 4)})
    (RES / "torchinfo.txt").write_text("\n".join(text), encoding="utf-8")
    pd.DataFrame(curves).to_csv(RES / "training_log.csv", index=False)
    df = pd.DataFrame(rows)
    df.to_csv(RES / "architecture_costs.csv", index=False)
    print(df.to_string())

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3), sharey=True)
    for a, col, lab in zip(ax, ("params", "latency_b1_ms", "latency_b128_ms"),
                           ("Parameters", "Latency, batch 1 (ms)", "Latency, batch 128 (ms)")):
        for _, r in df.iterrows():
            a.scatter(r[col], 100 * r["test_acc"], s=90)
            a.annotate(r["model"], (r[col], 100 * r["test_acc"]), xytext=(6, 6), textcoords="offset points")
        a.set(xlabel=lab, title="Accuracy vs " + lab.lower())
        a.margins(0.25)
        a.grid(alpha=0.3)
    ax[0].set_ylabel("Test accuracy (%)")
    fig.tight_layout()
    fig.savefig(RES / "tradeoff_plots.png", dpi=150)


if __name__ == "__main__":
    main()
