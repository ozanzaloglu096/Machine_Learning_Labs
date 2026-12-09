"""YAML-driven training with checkpoints and MLflow logging.

python lab06/src/train.py --config lab06/src/config.yaml --set epochs=3 batch_size=64
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import json
import time

import mlflow
import torch
import torch.nn.functional as F
import yaml

from common.models import MODELS
from common.utils import ROOT, accuracy, batches, load_fashion, n_params, peak_rss_mb, set_seed

CKPT = ROOT / "lab06" / "checkpoints"


def make_optimizer(cfg, model):
    if cfg["optimizer"] == "sgd":
        return torch.optim.SGD(model.parameters(), lr=cfg["lr"], momentum=cfg["momentum"])
    return torch.optim.Adam(model.parameters(), lr=cfg["lr"])


def make_scheduler(cfg, opt):
    s = torch.optim.lr_scheduler
    return {"none": lambda: None, "step": lambda: s.StepLR(opt, step_size=4, gamma=0.3),
            "cosine": lambda: s.CosineAnnealingLR(opt, T_max=cfg["epochs"]),
            "plateau": lambda: s.ReduceLROnPlateau(opt, factor=0.3, patience=1)}[cfg["scheduler"]]()


def val_loss(model, x, y):
    model.eval()
    with torch.no_grad():
        return sum(F.cross_entropy(model(a), b, reduction="sum").item() for a, b in batches(x, y, 500)) / len(x)


def train(cfg):
    set_seed(cfg["seed"])
    data = load_fashion()
    model = MODELS[cfg["model"]]()
    opt = make_optimizer(cfg, model)
    sched = make_scheduler(cfg, opt)
    hist, start = [], 1
    path = CKPT / (cfg["checkpoint"] or f"{cfg['run_name']}.pt")
    CKPT.mkdir(exist_ok=True)
    if cfg["resume"]:
        ck = torch.load(path, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        if sched:
            sched.load_state_dict(ck["scheduler"])
        torch.set_rng_state(ck["rng"])
        hist, start = ck["history"], ck["epoch"] + 1
    for ep in range(start, cfg["epochs"] + 1):
        model.train()
        t, total, lr = time.perf_counter(), 0.0, opt.param_groups[0]["lr"]
        for xb, yb in batches(*data["train"], cfg["batch_size"] * cfg["accumulation"], ep):
            opt.zero_grad()
            for xm, ym in zip(xb.split(cfg["batch_size"]), yb.split(cfg["batch_size"])):
                loss = F.cross_entropy(model(xm), ym, reduction="sum")
                (loss / len(xb)).backward()          # gradients add up over the micro-batches
                total += loss.item()
            opt.step()
        sec = time.perf_counter() - t
        vl = val_loss(model, *data["val"])
        if sched:
            sched.step(vl) if cfg["scheduler"] == "plateau" else sched.step()
        hist.append({"epoch": ep, "lr": lr, "train_loss": total / 55000, "val_loss": vl, "val_acc": accuracy(model, *data["val"]),
                     "seconds": sec, "samples_per_s": 55000 / sec})
        print(cfg["run_name"], {k: round(v, 4) for k, v in hist[-1].items()}, flush=True)
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict() if sched else None,
                    "rng": torch.get_rng_state(), "epoch": ep, "history": hist, "config": cfg}, path)
        if ep == cfg["stop_after"]:
            break
    sps = sorted(h["samples_per_s"] for h in hist)
    return {"params": n_params(model), "test_acc": accuracy(model, *data["test"]), "median_samples_per_s": sps[len(sps) // 2],
            "peak_rss_mb": peak_rss_mb(), "final_val_loss": hist[-1]["val_loss"], "history": hist, "checkpoint": str(path)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(Path(__file__).parent / "config.yaml"))
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--out")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    for kv in a.set:
        k, v = kv.split("=", 1)
        assert k in cfg, f"unknown option {k}"
        cfg[k] = yaml.safe_load(v)
    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    if mlflow.get_experiment_by_name(cfg["experiment"]) is None:
        mlflow.create_experiment(cfg["experiment"], artifact_location=(ROOT / "mlruns" / cfg["experiment"]).as_uri())
    mlflow.set_experiment(cfg["experiment"])
    with mlflow.start_run(run_name=cfg["run_name"]):
        mlflow.log_params(cfg)
        res = train(cfg)
        for h in res["history"]:
            mlflow.log_metrics({k: v for k, v in h.items() if k != "epoch"}, step=h["epoch"])
        mlflow.log_metrics({k: res[k] for k in ("test_acc", "median_samples_per_s", "peak_rss_mb")})
        mlflow.log_dict(cfg, "config.yaml")
        mlflow.log_artifact(res["checkpoint"])
    if a.out:
        Path(a.out).write_text(json.dumps({"config": cfg, **res}))


if __name__ == "__main__":
    main()
