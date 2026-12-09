"""Lab 9: controlled inference benchmark. The protocol is in lab09/protocol.md. Needs the Lab 3 CNN weights."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import inspect
import os
import tempfile
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
from scipy.stats import mannwhitneyu

from common.models import CNNModel, MLPModel
from common.utils import ROOT, cpu_name, fit, load_fashion, set_seed, time_runs, write_versions

RES = Path(__file__).resolve().parents[1] / "results"
DEFAULT_THREADS = torch.get_num_threads()


def load_cnn():
    m = CNNModel()
    m.load_state_dict(torch.load(ROOT / "lab03" / "results" / "cnn.pt"))
    return m.eval()


def single_sample(m, x):
    cold = [1000 * t for t in time_runs(lambda: m(x), 10, 0)]     # the 10 warm-up runs, kept to show the cold start
    warm = np.array([1000 * t for t in time_runs(lambda: m(x), 100, 0)])
    p50, p95, p99 = np.percentile(warm, [50, 95, 99])
    res = {"first_run_ms": cold[0], "second_run_ms": cold[1], "warmup_10th_ms": cold[9], "p50_ms": p50, "p95_ms": p95, "p99_ms": p99, "max_ms": warm.max(), "throughput_per_s": 1000 / warm.mean()}
    pd.Series(res).round(4).to_csv(RES / "latency_percentiles.csv", header=["value"], index_label="metric")
    pd.DataFrame({"run": range(1, 111), "phase": ["warm-up"] * 10 + ["measured"] * 100, "ms": cold + list(warm)}).to_csv(RES / "latency_raw.csv", index=False)
    print(pd.Series(res).to_string())
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].hist(warm, bins=30)
    for v, n, c in ((p50, "p50", "k"), (p95, "p95", "tab:orange"), (p99, "p99", "tab:red")):
        ax[0].axvline(v, ls="--", color=c, label=f"{n} = {v:.3f} ms")
    ax[0].set(xlabel="Latency (ms)", ylabel="Runs", title="100 measured runs")
    ax[0].legend()
    ax[1].semilogy(range(1, 111), cold + list(warm), ".-")
    ax[1].axvspan(0.5, 10.5, alpha=0.15, label="warm-up")
    ax[1].set(xlabel="Run number", ylabel="Latency (ms, log)", title="Cold start")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(RES / "latency_histogram.png", dpi=150)


def throughput(m):
    rows = []
    for b in (1, 2, 4, 8, 16, 32, 64, 128):
        x = torch.randn(b, 1, 28, 28)
        t = np.median(time_runs(lambda: m(x), 100, 10))
        rows.append({"batch": b, "median_ms": 1000 * t, "images_per_s": b / t})
    df = pd.DataFrame(rows).round(4)
    df.to_csv(RES / "throughput.csv", index=False)
    print(df.to_string())
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(df["batch"], df["images_per_s"], "o-")
    ax.set_xscale("log", base=2)
    ax.set_ylim(0)
    ax.set(xlabel="Batch size", ylabel="Images per second", title="Throughput")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RES / "throughput.png", dpi=150)


def threads(m):
    rows, tests = [], {"batch 1": torch.randn(1, 1, 28, 28), "batch 128": torch.randn(128, 1, 28, 28)}
    for n in sorted({1, 2, 4, 8, os.cpu_count()}):
        torch.set_num_threads(n)
        for k, x in tests.items():
            rows.append({"threads": n, "workload": k, "median_ms": 1000 * np.median(time_runs(lambda: m(x), 100, 10))})
    torch.set_num_threads(DEFAULT_THREADS)
    df = pd.DataFrame(rows)
    one = df[df["threads"] == 1].set_index("workload")["median_ms"]
    df["speedup"] = df["workload"].map(one) / df["median_ms"]
    df.round(4).to_csv(RES / "thread_scaling.csv", index=False)
    print(df.to_string())
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for k, g in df.groupby("workload"):
        ax.plot(g["threads"], g["speedup"], "o-", label=k)
    t = sorted(df["threads"].unique())
    ax.plot(t, t, "k--", label="ideal")
    ax.set(xlabel="Threads", ylabel="Speedup vs 1 thread", title=f"Thread scaling ({os.cpu_count()} cores)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RES / "thread_scaling.png", dpi=150)


def roofline(m):
    rows = []
    for n in (128, 256, 512, 1024, 2048):
        a, b = torch.randn(n, n), torch.randn(n, n)
        t = np.median(time_runs(lambda: a @ b, 20, 3))
        rows.append({"workload": f"matmul {n}", "flops": 2 * n**3, "bytes": 16 * n * n, "seconds": t})     # A, B read, C read + written
    N = 50_000_000
    a, b, c = torch.randn(N), torch.randn(N), torch.empty(N)
    t = np.median(time_runs(lambda: torch.add(a, b, out=c), 10, 2))
    rows.append({"workload": "element-wise add 50M", "flops": N, "bytes": 12 * N, "seconds": t})
    bw = 12 * N / t
    set_seed()
    for name, net, macs, par, act in (("CNN batch 128", m, 1031744, 20490, 784 + 16 * 784 * 2 + 16 * 196 * 2 + 32 * 196 * 2 + 1568 * 2 + 10),
                                      ("MLP batch 128", MLPModel().eval(), 234752, 235146, 784 + 512 + 256 + 10)):
        x = torch.randn(128, 1, 28, 28)
        t = np.median(time_runs(lambda: net(x), 50, 5))
        rows.append({"workload": name, "flops": 2 * macs * 128, "bytes": 4 * (par + 128 * act), "seconds": t})
    df = pd.DataFrame(rows)
    df["gflop_s"] = df["flops"] / df["seconds"] / 1e9
    df["intensity_flop_per_byte"] = df["flops"] / df["bytes"]
    peak = df["gflop_s"].max()
    balance = peak * 1e9 / bw
    df["roof_gflop_s"] = np.minimum(peak, df["intensity_flop_per_byte"] * bw / 1e9)
    df["class"] = np.where(df["intensity_flop_per_byte"] >= balance, "compute-bound", "memory-bound")
    df.round(6).to_csv(RES / "roofline.csv", index=False)
    info = {"cpu": cpu_name(), "cores": os.cpu_count(), "torch_threads": DEFAULT_THREADS, "best_measured_gflop_s": round(peak, 1), "measured_bandwidth_gb_s": round(bw / 1e9, 1), "machine_balance_flop_per_byte": round(balance, 2)}
    pd.Series(info).to_csv(RES / "roofline_machine.csv", header=["value"], index_label="metric")
    print(df.to_string(), "\n", info)
    fig, ax = plt.subplots(figsize=(8, 5))
    xs = np.logspace(-2, 3, 200)
    ax.loglog(xs, np.minimum(peak, xs * bw / 1e9), "k-", label="measured roof")
    for i, r in df.iterrows():
        ax.loglog(r["intensity_flop_per_byte"], r["gflop_s"], "osD^vP*X"[i], ms=9, label=r["workload"])
    ax.set(xlabel="Operational intensity (FLOP/byte)", ylabel="GFLOP/s", title="Roofline-style plot (measured limits)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RES / "roofline.png", dpi=150)


def runtimes(m, x):
    """PyTorch and ONNX Runtime, same thread count, 10 alternating rounds of 100 runs."""
    path = Path(tempfile.mkdtemp()) / "cnn.onnx"
    kw = {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}
    torch.onnx.export(m, (x,), str(path), input_names=["image"], output_names=["logits"], opset_version=17, **kw)
    so = ort.SessionOptions()
    so.intra_op_num_threads = DEFAULT_THREADS
    s = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    xn = x.numpy()
    fns = {"PyTorch": lambda: m(x), "ONNX Runtime": lambda: s.run(None, {"image": xn})}
    rows = []
    for rnd in range(10):
        for n in (list(fns) if rnd % 2 == 0 else list(fns)[::-1]):
            ms = [1000 * t for t in time_runs(fns[n], 100, 10)]
            rows.append({"round": rnd + 1, "runtime": n, "p50_ms": np.median(ms), "p95_ms": np.percentile(ms, 95), "p99_ms": np.percentile(ms, 99)})
    df = pd.DataFrame(rows)
    df.round(5).to_csv(RES / "runtime_rounds.csv", index=False)
    g = df.groupby("runtime")["p50_ms"]
    out = g.agg(median_of_rounds="median", min_round="min", max_round="max", std_between_rounds="std")
    out["p95_ms"] = df.groupby("runtime")["p95_ms"].median()
    out["mann_whitney_p"] = mannwhitneyu(g.get_group("PyTorch"), g.get_group("ONNX Runtime")).pvalue
    out.round(6).to_csv(RES / "runtime_comparison.csv")
    print(out.to_string())


def carbon(m, x):
    try:
        from codecarbon import OfflineEmissionsTracker
        from codecarbon.core import powermetrics
    except ImportError as e:
        print("CodeCarbon missing:", e)
        (RES / "energy_carbon.csv").write_text("CodeCarbon not installed\n")
        return
    powermetrics.is_powermetrics_available = lambda *a, **k: False     # powermetrics needs sudo; use the TDP-based estimate
    data, rows, N = load_fashion(), [], 20000

    def train():
        set_seed()
        fit(CNNModel(), data, 5, log="carbon run")

    def infer():
        with torch.no_grad():
            for _ in range(N):
                m(x)

    for name, fn, div in (("training run (5 epochs)", train, 1), ("single inference", infer, N)):
        tr = OfflineEmissionsTracker(country_iso_code="POL", save_to_file=False, log_level="error", measure_power_secs=1)
        tr.start()
        t = time.perf_counter()
        fn()
        sec = time.perf_counter() - t
        kg = tr.stop()
        e = tr.final_emissions_data
        rows.append({"workload": name, "seconds": sec / div, "energy_J": e.energy_consumed * 3.6e6 / div, "cpu_J": e.cpu_energy * 3.6e6 / div, "ram_J": e.ram_energy * 3.6e6 / div,
                     "co2_mg": (kg or 0) * 1e6 / div, "cpu_power_W": e.cpu_power, "cpu_model": e.cpu_model, "measured_repeats": div})
    pd.DataFrame(rows).to_csv(RES / "energy_carbon.csv", index=False)
    print(pd.DataFrame(rows).to_string())


def main():
    set_seed()
    m, x = load_cnn(), torch.randn(1, 1, 28, 28)
    with torch.no_grad():
        single_sample(m, x)      # first, so the cold start is real
        write_versions(RES)
        throughput(m)
        threads(m)
        roofline(m)
        runtimes(m, x)
    carbon(m, x)


if __name__ == "__main__":
    main()
