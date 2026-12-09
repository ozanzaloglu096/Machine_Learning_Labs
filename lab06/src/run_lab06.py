"""Lab 6 studies: profiling, workers, batch size, schedules, optimizers, accumulation, resume."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import json
import os
import subprocess
import tempfile
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile, record_function
from torch.utils.data import DataLoader, Subset

from common.models import CNNModel
from common.utils import ROOT, fashion_datasets, set_seed, split_indices, write_versions

RES = Path(__file__).resolve().parents[1] / "results"
STAGES = ["data loading", "forward", "backward", "optimizer"]


def run(name, **kw):
    """Each training runs in its own process, so peak memory is measured per run."""
    out = Path(tempfile.gettempdir()) / f"lab06_{os.getpid()}.json"
    subprocess.run([sys.executable, str(Path(__file__).parent / "train.py"), "--out", str(out), "--set", f"run_name={name}",
                    *[f"{k}={v}" for k, v in kw.items()]], check=True)
    res = json.loads(out.read_text())
    out.unlink()
    return res


def epoch_steps(loader, model, opt, max_steps=None):
    """One epoch with the real torchvision pipeline; returns seconds per stage."""
    t = dict.fromkeys(STAGES, 0.0)
    it, step = iter(loader), 0
    while max_steps is None or step < max_steps:
        a = time.perf_counter()
        with record_function("stage: data loading"):
            b = next(it, None)
        t["data loading"] += time.perf_counter() - a
        if b is None:
            break
        a = time.perf_counter()
        with record_function("stage: forward"):
            loss = F.cross_entropy(model(b[0]), b[1])
        c = time.perf_counter()
        with record_function("stage: backward"):
            opt.zero_grad()
            loss.backward()
        d = time.perf_counter()
        with record_function("stage: optimizer"):
            opt.step()
        t["forward"] += c - a
        t["backward"] += d - c
        t["optimizer"] += time.perf_counter() - d
        step += 1
    return t


def fresh():
    set_seed()
    m = CNNModel()
    return m, torch.optim.Adam(m.parameters(), lr=1e-3)


def profiling(train_set):
    loader = DataLoader(train_set, batch_size=128, shuffle=True)
    t = epoch_steps(loader, *fresh())
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        epoch_steps(loader, *fresh(), max_steps=50)
    ev = {e.key: e.cpu_time_total / 1e6 for e in prof.key_averages() if e.key.startswith("stage: ")}
    df = pd.DataFrame({"stage": STAGES, "full_epoch_s": [t[s] for s in STAGES], "profiler_50_steps_s": [ev["stage: " + s] for s in STAGES]})
    df["full_epoch_share_pct"] = 100 * df["full_epoch_s"] / df["full_epoch_s"].sum()
    df["profiler_share_pct"] = 100 * df["profiler_50_steps_s"] / df["profiler_50_steps_s"].sum()
    df.round(3).to_csv(RES / "profile_breakdown.csv", index=False)
    (RES / "profiler_top_ops.txt").write_text(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=15), encoding="utf-8")
    print(df.to_string())


def workers(train_set):
    rows = []
    for w in (0, 1, 2, 4, 8):
        loader = DataLoader(train_set, batch_size=128, shuffle=True, num_workers=w)
        a = time.perf_counter()
        it = iter(loader)
        next(it)
        first = time.perf_counter() - a
        for _ in it:
            pass
        load = time.perf_counter() - a
        a = time.perf_counter()
        wait = epoch_steps(loader, *fresh())["data loading"]
        rows.append({"num_workers": w, "first_batch_s": first, "loading_only_epoch_s": load, "training_epoch_s": time.perf_counter() - a, "waiting_for_data_s": wait})
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows).round(3)
    df.to_csv(RES / "num_workers.csv", index=False)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for c, lab in (("training_epoch_s", "Training epoch"), ("loading_only_epoch_s", "Loading only"), ("waiting_for_data_s", "Time training waits for data"), ("first_batch_s", "Time to first batch")):
        ax.plot(df["num_workers"], df[c], "o-", label=lab)
    ax.set(xlabel="num_workers", ylabel="Seconds", title="DataLoader workers", xticks=df["num_workers"])
    ax.set_ylim(0)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RES / "num_workers.png", dpi=150)


def table(runs, cols, file):
    df = pd.DataFrame([{"run": n, **{c: r[c] for c in cols}} for n, r in runs.items()]).round(4)
    df.to_csv(RES / file, index=False)
    print(df.to_string())


def curves(runs, file, title, metric="val_loss"):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for i, (n, r) in enumerate(runs.items()):
        ax.plot([h["epoch"] for h in r["history"]], [h[metric] for h in r["history"]], ["o-", "s--", "^:", "d-.", "x-"][i % 5], label=n)
    ax.set(xlabel="Epoch", ylabel=metric.replace("_", " "), title=title)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RES / file, dpi=150)


def main():
    set_seed()
    write_versions(RES)
    train_set = Subset(fashion_datasets()[0], split_indices()[0].tolist())
    profiling(train_set)
    workers(train_set)

    r = {f"batch {b}": run(f"batch_{b}", batch_size=b) for b in (32, 64, 128, 256, 512)}
    table(r, ["median_samples_per_s", "peak_rss_mb", "test_acc", "final_val_loss"], "batch_size.csv")

    r = {"SGD+momentum, constant": run("sgd_constant", optimizer="sgd", lr=0.05, epochs=10)}
    for s, n in (("step", "StepLR"), ("cosine", "CosineAnnealingLR"), ("plateau", "ReduceLROnPlateau")):
        r[f"SGD+momentum, {n}"] = run(f"sgd_{s}", optimizer="sgd", lr=0.05, epochs=10, scheduler=s)
    r["Adam, constant"] = run("adam_constant", epochs=10)
    table(r, ["test_acc", "final_val_loss"], "schedules_optimizers.csv")
    curves(r, "schedules_optimizers.png", "Validation loss, 10 epochs")

    r = {"batch 256": run("batch_256_direct", batch_size=256), "batch 64 x 4": run("batch_64x4", batch_size=64, accumulation=4)}
    table(r, ["test_acc", "final_val_loss", "peak_rss_mb", "median_samples_per_s"], "grad_accumulation.csv")
    curves(r, "grad_accumulation.png", "Gradient accumulation", "train_loss")

    full = run("uninterrupted", epochs=6)
    run("interrupted", epochs=6, stop_after=3, checkpoint="resume.pt")
    res = run("resumed", epochs=6, resume="true", checkpoint="resume.pt")
    r = {"uninterrupted": full, "stopped at 3, resumed": res}
    curves(r, "resume.png", "Resume from checkpoint", "train_loss")
    pd.DataFrame([{"epoch": a["epoch"], "uninterrupted_loss": a["train_loss"], "resumed_loss": b["train_loss"], "difference": abs(a["train_loss"] - b["train_loss"])}
                  for a, b in zip(full["history"], res["history"])]).to_csv(RES / "resume.csv", index=False)

    import mlflow      # imported here so DataLoader worker processes start quickly

    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    runs = mlflow.search_runs(experiment_names=["lab06"], order_by=["attributes.start_time ASC"])
    keep = [c for c in runs.columns if c in ("run_id", "status", "start_time", "end_time", "tags.mlflow.runName") or c.startswith(("params.", "metrics."))]
    runs[keep].to_csv(RES / "mlflow_runs.csv", index=False)


if __name__ == "__main__":
    main()
