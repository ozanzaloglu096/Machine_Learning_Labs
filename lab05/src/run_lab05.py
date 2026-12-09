"""Lab 5: check the autograd engine, train on two moons, and time PyTorch execution modes."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split

from autograd import Value
from common.models import CNNModel, MLPModel
from common.utils import SEED, median_ms, set_seed, write_versions

RES = Path(__file__).resolve().parents[1] / "results"


def check_gradients():
    rng = np.random.default_rng(SEED)
    vals = rng.normal(size=(3, 5))

    def f(v):
        a, b, c = v
        return sum((((x * y + z) ** 2).relu() for x, y, z in zip(a, b, c)), Value(0))

    nodes = [[Value(x) for x in r] for r in vals]
    f(nodes).backward()
    ours = np.array([[n.grad for n in r] for r in nodes])
    t = torch.tensor(vals, requires_grad=True)
    ((t[0] * t[1] + t[2]) ** 2).relu().sum().backward()
    num, eps = np.zeros_like(vals), 1e-6
    for i in np.ndindex(vals.shape):
        up, dn = vals.copy(), vals.copy()
        up[i] += eps
        dn[i] -= eps
        num[i] = (f([[Value(x) for x in r] for r in up]).data - f([[Value(x) for x in r] for r in dn]).data) / (2 * eps)
    res = {"max_abs_diff_vs_pytorch": abs(ours - t.grad.numpy()).max(), "max_abs_diff_vs_numerical": abs(ours - num).max()}
    assert max(res.values()) < 1e-6, res
    return res


def engine_epoch(p, X, y, order, lr, bs):
    W1, b1, W2, b2 = p
    flat = [v for r in W1 for v in r] + b1 + W2 + b2
    for i in range(0, len(X), bs):
        j = order[i:i + bs]
        loss = Value(0)
        for k in j:
            h = [(W1[u][0] * X[k, 0] + W1[u][1] * X[k, 1] + b1[u]).relu() for u in range(8)]
            z = b2[0]
            for u in range(8):
                z = z + W2[u] * h[u]
            q = z.sigmoid()
            loss = loss - (q.log() if y[k] else (1 - q).log())
        for v in flat:
            v.grad = 0.0
        (loss * (1 / len(j))).backward()
        for v in flat:
            v.data -= lr * v.grad


def torch_epoch(p, X, y, order, lr, bs):
    W1, b1, W2, b2 = p
    for i in range(0, len(X), bs):
        j = order[i:i + bs]
        q = torch.sigmoid(F.relu(X[j] @ W1.T + b1) @ W2 + b2)
        grads = torch.autograd.grad(F.binary_cross_entropy(q, y[j]), p)
        with torch.no_grad():
            for v, g in zip(p, grads):
                v -= lr * g


def moons(epochs=40, lr=0.5, bs=32):
    X, y = make_moons(n_samples=1000, noise=0.1, random_state=42)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=SEED)
    rng = np.random.default_rng(SEED)
    init = [rng.normal(0, 0.7, (8, 2)), np.zeros(8), rng.normal(0, 0.7, 8), np.zeros(1)]
    orders = [rng.permutation(len(Xtr)) for _ in range(epochs)]
    mine = [[[Value(v) for v in r] for r in init[0]]] + [[Value(v) for v in a] for a in init[1:]]
    ref = [torch.tensor(a, requires_grad=True) for a in init]
    Xt, yt = torch.tensor(Xtr), torch.tensor(ytr, dtype=torch.float64)

    for o in orders:
        engine_epoch(mine, Xtr, ytr, o, lr, bs)
        torch_epoch(ref, Xt, yt, torch.from_numpy(o), lr, bs)
    arr = [np.array([[v.data for v in r] for r in mine[0]])] + [np.array([v.data for v in a]) for a in mine[1:]]

    def acc(w):
        return float(np.mean(((np.maximum(0, Xte @ w[0].T + w[1]) @ w[2] + w[3]) > 0) == yte))

    tw = [v.detach().numpy().copy() for v in ref]
    out = {"engine_test_acc": acc(arr), "pytorch_test_acc": acc(tw),
           "max_weight_difference_after_training": max(abs(a - b).max() for a, b in zip(arr, tw))}
    o = orders[0]
    for name, fn in (("engine", lambda: engine_epoch(mine, Xtr, ytr, o, lr, bs)),
                     ("pytorch", lambda: torch_epoch(ref, Xt, yt, torch.from_numpy(o), lr, bs))):
        out[f"{name}_epoch_ms"] = median_ms(fn, 5)
    out["pytorch_speedup"] = out["engine_epoch_ms"] / out["pytorch_epoch_ms"]
    return out


def graph_text(model, x):
    out, lines, seen = model(x).sum(), [], {}

    def walk(fn, d):
        if fn is None or id(fn) in seen:
            return
        seen[id(fn)] = fn      # keep a reference so ids stay unique
        lines.append("  " * d + type(fn).__name__)
        for nxt, _ in fn.next_functions:
            walk(nxt, d + 1)

    walk(out.grad_fn, 0)
    return "\n".join(lines)


def execution_modes():
    rows = []
    for name, cls in (("MLP", MLPModel), ("CNN", CNNModel)):
        for bs in (1, 128):
            set_seed()
            m, x = cls().eval(), torch.randn(bs, 1, 28, 28)
            with torch.no_grad():
                variants = {"eager": (m, 0.0)}
                t = time.perf_counter()
                tr = torch.jit.freeze(torch.jit.trace(m, x))
                for _ in range(5):
                    tr(x)
                variants["jit.trace"] = (tr, time.perf_counter() - t)
                try:
                    t = time.perf_counter()
                    c = torch.compile(m)
                    c(x)
                    variants["torch.compile"] = (c, time.perf_counter() - t)
                except Exception as e:
                    print("torch.compile not available:", type(e).__name__, str(e)[:200])
                for v, (f, setup) in variants.items():
                    rows.append({"model": name, "batch": bs, "mode": v, "setup_s": round(setup, 3), "median_ms": median_ms(lambda: f(x), 200, 20)})
    df = pd.DataFrame(rows)
    base = df[df["mode"] == "eager"].set_index(["model", "batch"])["median_ms"]
    df["speedup_vs_eager"] = [base[(r.model, r.batch)] / r.median_ms for r in df.itertuples()]
    return df.round(4)


def contiguity():
    big = torch.randn(2000, 8000)
    sl, tp, other = big[:, ::4], torch.randn(2000, 2000).t(), torch.randn(2000, 2000)
    info = "\n".join(f"{n}: shape {tuple(t.shape)}, dtype {t.dtype}, stride {t.stride()}, contiguous {t.is_contiguous()}"
                     for n, t in (("big", big), ("big[:, ::4]", sl), ("transpose", tp), ("transpose.contiguous()", tp.contiguous())))
    rows = []
    for view, t in (("every 4th column", sl), ("transpose", tp)):
        c = t.contiguous()
        for op, f in (("sum", lambda a: a.sum()), ("add to contiguous tensor", lambda a: a + other), ("copy to 1-D (clone + flatten)", lambda a: a.reshape(-1).clone())):
            a, b = median_ms(lambda: f(c), 30, 3), median_ms(lambda: f(t), 30, 3)
            rows.append({"view": view, "operation": op, "contiguous_ms": a, "non_contiguous_ms": b, "slowdown": b / a})
    return info, pd.DataFrame(rows).round(4)


def main():
    set_seed()
    write_versions(RES)
    res = {**check_gradients(), **moons()}
    pd.Series(res).to_csv(RES / "autograd_results.csv", header=["value"], index_label="metric")
    print(pd.Series(res).to_string())
    (RES / "pytorch_graph.txt").write_text(graph_text(CNNModel(), torch.randn(1, 1, 28, 28)) + "\n")
    info, df = contiguity()
    (RES / "tensor_layout.txt").write_text(info + "\n")
    df.to_csv(RES / "contiguity.csv", index=False)
    print(info, "\n", df.to_string())
    df = execution_modes()
    df.to_csv(RES / "execution_modes.csv", index=False)
    print(df.to_string())


if __name__ == "__main__":
    main()
