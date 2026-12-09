"""Lab 7: magnitude pruning, structured pruning and knowledge distillation on Fashion-MNIST."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import copy
import gzip
import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn.functional as F

from common.models import FlexCNN
from common.utils import ROOT, accuracy, fit, latency, load_fashion, n_params, set_seed, state_kb, write_versions

RES = Path(__file__).resolve().parents[1] / "results"
CKPT = ROOT / "lab07" / "checkpoints"
LAYERS = ["conv1", "conv2", "fc1", "fc2"]
PJ_PER_MAC = 4.6     # 32-bit float multiply + add, 45 nm (Horowitz, ISSCC 2014)


def save(model, name, acc):
    CKPT.mkdir(exist_ok=True)
    torch.save({"widths": model.widths, "state": model.state_dict(), "test_acc": acc}, CKPT / f"{name}.pt")


def make_masks(model, sparsity, scope):
    w = {n: getattr(model, n).weight.detach().abs() for n in LAYERS}

    def cut(t):
        k = int(sparsity * t.numel())
        return t.flatten().kthvalue(k).values if k else torch.tensor(-1.0)

    if scope == "global":
        th = cut(torch.cat([t.flatten() for t in w.values()]))
        return {n: (t > th).float() for n, t in w.items()}
    return {n: (t > cut(t)).float() for n, t in w.items()}


def apply_masks(model, masks):
    with torch.no_grad():
        for n, m in masks.items():
            getattr(model, n).weight.mul_(m)


def sparse_kb(model):
    """Weights in CSR (float32 values + int32 indices), biases dense."""
    total = 0
    for n in LAYERS:
        layer, b = getattr(model, n), io.BytesIO()
        sp.save_npz(b, sp.csr_matrix(layer.weight.detach().flatten(1).numpy()), compressed=False)
        total += len(b.getvalue()) + 4 * layer.bias.numel()
    return total / 1024


def gzip_kb(model):
    b = io.BytesIO()
    torch.save(model.state_dict(), b)
    return len(gzip.compress(b.getvalue())) / 1024


def remove_filters(model, frac):
    """Build a smaller network that keeps only the conv filters with the largest L2 norm."""
    c1, c2, h = model.widths

    def top(layer, n):
        keep = n - int(round(frac * n))
        return layer.weight.detach().flatten(1).norm(dim=1).topk(keep).indices.sort().values

    k1, k2 = top(model.conv1, c1), top(model.conv2, c2)
    new = FlexCNN(len(k1), len(k2), h)
    cols = (k2[:, None] * 49 + torch.arange(49)).flatten()
    with torch.no_grad():
        new.conv1.weight.copy_(model.conv1.weight[k1])
        new.conv1.bias.copy_(model.conv1.bias[k1])
        new.conv2.weight.copy_(model.conv2.weight[k2][:, k1])
        new.conv2.bias.copy_(model.conv2.bias[k2])
        new.fc1.weight.copy_(model.fc1.weight[:, cols])
        new.fc1.bias.copy_(model.fc1.bias)
        new.fc2.load_state_dict(model.fc2.state_dict())
    return new


def main():
    set_seed()
    write_versions(RES)
    data = load_fashion()
    base = FlexCNN(32, 64, 320)
    fit(base, data, 5, log="baseline")
    base_acc = accuracy(base, *data["test"])
    save(base, "baseline", base_acc)

    # Unstructured pruning. The 0% runs get the same 3 fine-tuning epochs, so the comparison is fair.
    rows = []
    for scope in ("global", "per-layer"):
        for s in (0, 0.25, 0.5, 0.75, 0.9, 0.95):
            if s == 0 and scope == "per-layer":
                rows.append({**rows[0], "scope": scope})
                continue
            set_seed()
            m = copy.deepcopy(base)
            masks = make_masks(m, s, scope)
            apply_masks(m, masks)
            before = accuracy(m, *data["test"])
            fit(m, data, 3, after_step=lambda q: apply_masks(q, masks), log=f"{scope} {s}")
            total = sum(v.numel() for v in masks.values())
            rows.append({"scope": scope, "sparsity": s, "measured_sparsity": 1 - sum(int((getattr(m, n).weight != 0).sum()) for n in LAYERS) / total,
                         "acc_before_finetune": before, "acc_after_finetune": accuracy(m, *data["test"]), "latency_b1_ms": latency(m),
                         "dense_kb": state_kb(m), "sparse_csr_kb": sparse_kb(m), "dense_gzip_kb": gzip_kb(m)})
            if scope == "global" and s == 0.9:
                save(m, "unstructured90", rows[-1]["acc_after_finetune"])
    un = pd.DataFrame(rows).round(4)
    un.to_csv(RES / "unstructured_pruning.csv", index=False)
    print(un.to_string())

    rows = []
    for f in (0.10, 0.25, 0.50):
        set_seed()
        m = remove_filters(base, f)
        before = accuracy(m, *data["test"])
        fit(m, data, 3, log=f"structured {f}")
        acc = accuracy(m, *data["test"])
        save(m, f"structured{int(100 * f)}", acc)
        rows.append({"filters_removed": f, "widths": "-".join(map(str, m.widths)), "params": n_params(m), "macs": m.macs(), "acc_before_finetune": before,
                     "acc_after_finetune": acc, "size_kb": state_kb(m), "latency_b1_ms": latency(m), "latency_b128_ms": latency(m, 128, 20)})
    st = pd.DataFrame(rows).round(4)
    st.to_csv(RES / "structured_pruning.csv", index=False)
    print(st.to_string())

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.3), sharey=True)
    for scope, g in un.groupby("scope"):
        line, = ax[0].plot(100 * g["sparsity"], 100 * g["acc_after_finetune"], "o-", label=f"{scope}, fine-tuned")
        ax[0].plot(100 * g["sparsity"], 100 * g["acc_before_finetune"], "x:", color=line.get_color(), alpha=0.6, label=f"{scope}, before fine-tuning")
    ax[1].plot([0] + list(100 * st["filters_removed"]), [100 * un["acc_after_finetune"][0]] + list(100 * st["acc_after_finetune"]), "o-", label="fine-tuned")
    ax[1].plot([0] + list(100 * st["filters_removed"]), [100 * base_acc] + list(100 * st["acc_before_finetune"]), "x:", label="before fine-tuning")
    ax[0].set(title="Unstructured (weights)", xlabel="Sparsity (%)", ylabel="Test accuracy (%)")
    ax[1].set(title="Structured (whole filters)", xlabel="Filters removed (%)")
    for a in ax:
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RES / "sparsity_curves.png", dpi=150)

    # Distillation: same initial weights and batch order for both students.
    T, alpha = 4.0, 0.5
    base.eval()

    def kd(model, x, y):
        with torch.no_grad():
            soft = F.softmax(base(x) / T, dim=1)
        out = model(x)
        return alpha * F.cross_entropy(out, y) + (1 - alpha) * T * T * F.kl_div(F.log_softmax(out / T, dim=1), soft, reduction="batchmean")

    runs = []
    for seed in (42, 43, 44):
        for name, loss in (("plain", None), ("distilled", kd)):
            set_seed(seed)
            m = FlexCNN(16, 32, 64)
            fit(m, data, 5, loss_fn=loss, log=f"student {name} seed {seed}")
            runs.append({"student": name, "seed": seed, "test_acc": accuracy(m, *data["test"]), "params": n_params(m), "size_kb": state_kb(m), "latency_b1_ms": latency(m)})
            if seed == 42:
                save(m, f"student_{name}", runs[-1]["test_acc"])
    ds = pd.DataFrame(runs).round(4)
    ds.to_csv(RES / "distillation.csv", index=False)
    print(ds.to_string())

    out = []
    for name, ck, ep in (("Baseline", "baseline", "5"), ("Unstructured 90%", "unstructured90", "5 + 3"), ("Structured 50%", "structured50", "5 + 3"),
                         ("Student, plain", "student_plain", "5"), ("Student, distilled", "student_distilled", "5 + 5 (teacher)")):
        c = torch.load(CKPT / f"{ck}.pt", weights_only=False)
        m = FlexCNN(*c["widths"])
        m.load_state_dict(c["state"])
        out.append({"model": name, "data_epochs_of_55k": ep, "test_acc": c["test_acc"], "nonzero_params": sum(int((p != 0).sum()) for p in m.parameters()),
                    "size_kb": sparse_kb(m) if "90" in ck else state_kb(m), "macs_executed": m.macs(), "latency_b1_ms": latency(m, 1, 200),
                    "mac_energy_uJ_estimate": m.macs() * PJ_PER_MAC / 1e6})
    df = pd.DataFrame(out).round(4)
    df.to_csv(RES / "efficiency_summary.csv", index=False)
    print(df.to_string())


if __name__ == "__main__":
    main()
