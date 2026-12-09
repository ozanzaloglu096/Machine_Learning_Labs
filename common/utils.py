"""Helpers shared by all labs: seeds, versions, timing, Fashion-MNIST loading."""
import platform
import random
import statistics
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SEED = 42
MEAN, STD = 0.2860, 0.3530

PACKAGES = [
    "numpy", "pandas", "scikit-learn", "scipy", "matplotlib", "seaborn", "torch", "torchvision",
    "torchinfo", "thop", "onnx", "onnxruntime", "mlflow", "memory-profiler", "psutil", "codecarbon",
    "fastapi", "uvicorn", "pytest", "httpx", "locust", "requests", "pyarrow", "joblib", "tqdm", "pyyaml",
]


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cpu_name():
    try:
        return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return platform.processor() or platform.machine()


def write_versions(results_dir):
    lines = [f"Python: {platform.python_version()}", f"Platform: {platform.platform()}", f"CPU: {cpu_name()}"]
    for p in PACKAGES:
        try:
            lines.append(f"{p}: {metadata.version(p)}")
        except metadata.PackageNotFoundError:
            lines.append(f"{p}: not installed")
    text = "\n".join(lines) + "\n"
    print(text)
    Path(results_dir).mkdir(parents=True, exist_ok=True)
    (Path(results_dir) / "versions.txt").write_text(text)


def time_runs(fn, repeats, warmup=1):
    """Return the list of run times in seconds, measured after the warm-up calls."""
    for _ in range(warmup):
        fn()
    out = []
    for _ in range(repeats):
        t = time.perf_counter()
        fn()
        out.append(time.perf_counter() - t)
    return out


def median_ms(fn, repeats, warmup=1):
    return 1000 * statistics.median(time_runs(fn, repeats, warmup))


def peak_rss_mb():
    import resource
    v = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return v / 1024**2 if sys.platform == "darwin" else v / 1024


def transform():
    from torchvision import transforms
    return transforms.Compose([transforms.ToTensor(), transforms.Normalize((MEAN,), (STD,))])


def fashion_datasets():
    """Official torchvision datasets with the transform required by the manual."""
    from torchvision import datasets
    return (datasets.FashionMNIST(root=str(DATA), train=True, download=True, transform=transform()),
            datasets.FashionMNIST(root=str(DATA), train=False, download=True, transform=transform()))


def split_indices():
    import torch
    perm = torch.randperm(60000, generator=torch.Generator().manual_seed(SEED))
    return perm[:55000], perm[55000:]


def load_fashion():
    """Same data as fashion_datasets(), normalised once and kept in memory (55k / 5k / 10k)."""
    tr, te = fashion_datasets()

    def prep(ds):
        return (ds.data.unsqueeze(1).float() / 255 - MEAN) / STD, ds.targets.clone().long()

    x, y = prep(tr)
    a, b = split_indices()
    return {"train": (x[a], y[a]), "val": (x[b], y[b]), "test": prep(te)}


def batches(x, y, batch_size, epoch=None):
    """Mini-batches. With an epoch number the order is shuffled by a per-epoch seed."""
    import torch
    n = len(x)
    if epoch is None:
        idx = torch.arange(n)
    else:
        idx = torch.randperm(n, generator=torch.Generator().manual_seed(SEED + epoch))
    for i in range(0, n, batch_size):
        j = idx[i:i + batch_size]
        yield x[j], y[j]


def accuracy(model, x, y, batch_size=500):
    import torch
    model.eval()
    ok = 0
    with torch.no_grad():
        for xb, yb in batches(x, y, batch_size):
            ok += (model(xb).argmax(1) == yb).sum().item()
    return ok / len(x)


def fit(model, data, epochs, lr=1e-3, batch_size=128, loss_fn=None, after_step=None, log=""):
    """Adam training loop. loss_fn(model, x, y) and after_step(model) are optional hooks."""
    import torch
    import torch.nn.functional as F
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    hist = []
    for ep in range(1, epochs + 1):
        model.train()
        t, total, n = time.perf_counter(), 0.0, 0
        for xb, yb in batches(*data["train"], batch_size, ep):
            opt.zero_grad()
            loss = loss_fn(model, xb, yb) if loss_fn else F.cross_entropy(model(xb), yb)
            loss.backward()
            opt.step()
            if after_step:
                after_step(model)
            total += loss.item() * len(xb)
            n += len(xb)
        hist.append({"epoch": ep, "train_loss": total / n, "val_acc": accuracy(model, *data["val"]),
                     "seconds": time.perf_counter() - t})
        print(f"{log} epoch {ep}: loss {total / n:.4f} val_acc {hist[-1]['val_acc']:.4f} "
              f"({hist[-1]['seconds']:.1f}s)", flush=True)
    return hist


def latency(model, batch=1, repeats=100, warmup=10):
    import torch
    model.eval()
    x = torch.randn(batch, 1, 28, 28, generator=torch.Generator().manual_seed(SEED))
    with torch.no_grad():
        return median_ms(lambda: model(x), repeats, warmup)


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def state_kb(model):
    import io
    import torch
    b = io.BytesIO()
    torch.save(model.state_dict(), b)
    return len(b.getvalue()) / 1024
