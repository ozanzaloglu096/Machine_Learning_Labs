"""Lab 2: two-hidden-layer network from scratch in NumPy."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from common.utils import SEED, median_ms, set_seed, write_versions

RES = Path(__file__).resolve().parents[1] / "results"


def load():
    X, y = load_digits(return_X_y=True)
    return train_test_split(X / 16.0, np.eye(10)[y], test_size=0.30, stratify=y, random_state=SEED)


def init(width, std=0.01):
    """Weights from a zero-mean normal. N(0, 0.01) is read as std=0.01 or, alternatively, variance=0.01 (std=0.1)."""
    rng = np.random.default_rng(SEED)
    p = {}
    for i, (a, b) in enumerate([(64, width), (width, width), (width, 10)], 1):
        p[f"W{i}"] = rng.normal(0, std, (a, b))
        p[f"b{i}"] = np.zeros(b)
    return p


def softmax(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def forward(X, p):
    z1 = X @ p["W1"] + p["b1"]
    a1 = np.maximum(0, z1)
    z2 = a1 @ p["W2"] + p["b2"]
    a2 = np.maximum(0, z2)
    return softmax(a2 @ p["W3"] + p["b3"]), (a1, a2)


def cross_entropy(y, probs):
    return -np.sum(y * np.log(np.clip(probs, 1e-15, 1))) / len(y)


def backward(X, y, p, probs, cache):
    a1, a2 = cache
    m = len(X)
    d3 = (probs - y) / m                 # softmax + cross-entropy
    d2 = (d3 @ p["W3"].T) * (a2 > 0)     # chain rule through ReLU
    d1 = (d2 @ p["W2"].T) * (a1 > 0)
    return {"W3": a2.T @ d3, "b3": d3.sum(0), "W2": a1.T @ d2, "b2": d2.sum(0), "W1": X.T @ d1, "b1": d1.sum(0)}


def gradient_check(X, y, n=10, eps=1e-5):
    """Central differences on n random weights. std=0.1 keeps the slopes well above round-off."""
    p = init(16, std=0.1)
    g = backward(X, y, p, *forward(X, p))
    rng = np.random.default_rng(SEED)
    rows = []
    while len(rows) < n:
        k = f"W{rng.integers(1, 4)}"
        i = tuple(int(rng.integers(s)) for s in p[k].shape)
        if g[k][i] == 0:                 # always-blank pixel or dead unit: nothing to compare
            continue
        old = p[k][i]
        p[k][i] = old + eps
        up = cross_entropy(y, forward(X, p)[0])
        p[k][i] = old - eps
        down = cross_entropy(y, forward(X, p)[0])
        p[k][i] = old
        num = (up - down) / (2 * eps)
        rel = abs(num - g[k][i]) / max(abs(num) + abs(g[k][i]), 1e-12)
        rows.append({"weight": f"{k}{list(i)}", "analytic": g[k][i], "numeric": num, "relative_error": rel, "pass": rel < 1e-6})
    return pd.DataFrame(rows)


def train(data, width, lr, std, epochs=50, batch=32):
    Xtr, Xte, ytr, yte = data
    p, rng, losses = init(width, std), np.random.default_rng(SEED), []
    for _ in range(epochs):
        order = rng.permutation(len(Xtr))
        for i in range(0, len(Xtr), batch):
            j = order[i:i + batch]
            g = backward(Xtr[j], ytr[j], p, *forward(Xtr[j], p))
            for k in p:
                p[k] -= lr * g[k]
        losses.append(cross_entropy(ytr, forward(Xtr, p)[0]))
    return losses, np.mean(forward(Xte, p)[0].argmax(1) == yte.argmax(1))


def main():
    set_seed()
    write_versions(RES)
    data = load()
    X, y = data[0][:32], data[2][:32]
    checks = []
    for w in (16, 64):
        p = init(w)
        probs, _ = forward(X, p)
        assert probs.shape == (32, 10) and np.allclose(probs.sum(1), 1, atol=1e-6)
        checks.append(f"W={w}: shapes { {k: v.shape for k, v in p.items()} }, output {probs.shape}, "
                      f"max |row sum - 1| {abs(probs.sum(1) - 1).max():.1e}, untrained loss {cross_entropy(y, probs):.4f} (ln 10 = {np.log(10):.4f})")
    (RES / "sanity_checks.txt").write_text("\n".join(checks) + "\n")
    print("\n".join(checks))

    gc = gradient_check(X, y)
    gc.to_csv(RES / "gradient_check.csv", index=False)
    print(gc.to_string(), f"\npassed {gc['pass'].sum()}/10")
    assert gc["pass"].sum() >= 9

    rows, curves = [], []
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for a, std in zip(ax, (0.01, 0.1)):
        for w in (16, 64):
            for lr in (0.001, 0.01, 0.1):
                losses, acc = train(data, w, lr, std)
                a.plot(range(1, 51), losses, "-" if w == 64 else "--", label=f"W={w}, lr={lr}")
                rows.append({"init_std": std, "width": w, "lr": lr, "final_train_loss": round(losses[-1], 4), "test_accuracy": round(acc, 4)})
                curves += [{"init_std": std, "width": w, "lr": lr, "epoch": e, "train_loss": v} for e, v in enumerate(losses, 1)]
        a.set(title=f"Initial weights: std = {std}", xlabel="Epoch", ylabel="Training loss")
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RES / "loss_curves.png", dpi=150)
    pd.DataFrame(rows).to_csv(RES / "accuracy.csv", index=False)
    pd.DataFrame(curves).to_csv(RES / "epoch_log.csv", index=False)
    print(pd.DataFrame(rows).to_string())

    t = []
    for w in (16, 64):
        p = init(w, 0.1)
        probs, cache = forward(X, p)
        t.append({"width": w, "batch": 32, "forward_ms": median_ms(lambda: forward(X, p), 100),
                  "backward_ms": median_ms(lambda: backward(X, y, p, probs, cache), 100)})
    pd.DataFrame(t).round(5).to_csv(RES / "timing.csv", index=False)
    print(pd.DataFrame(t).to_string())


if __name__ == "__main__":
    main()
