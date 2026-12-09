"""Lab 1: baselines and first system measurements."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import os
import threading
import time

import joblib
import numpy as np
import pandas as pd
import psutil
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from common.utils import SEED, set_seed, time_runs, write_versions

RES = Path(__file__).resolve().parents[1] / "results"


def peak_rss(fn):
    """Peak resident memory (MB) while fn runs, sampled every millisecond."""
    proc, peak, stop = psutil.Process(), [0], threading.Event()

    def sample():
        while not stop.is_set():
            peak[0] = max(peak[0], proc.memory_info().rss)
            time.sleep(0.001)

    th = threading.Thread(target=sample)
    th.start()
    fn()
    stop.set()
    th.join()
    return max(peak[0], proc.memory_info().rss) / 1024**2


def fits(tier, mem_mb, lat_ms, size_kb):
    """Budgets from the manual. Memory is the RAM available on the tier, so using less is fine."""
    mem_max, lat_max, size_max = {
        "Cloud": (float("inf"), 100, 500 * 1024), "Edge": (1024, 50, 50 * 1024),
        "Mobile": (256, 20, 10 * 1024), "TinyML": (0.25, 10, 100)}[tier]
    failed = [n for n, v, m in (("memory", mem_mb, mem_max), ("latency", lat_ms, lat_max), ("size", size_kb, size_max)) if v > m]
    return "yes" if not failed else "no (" + ", ".join(failed) + ")"


def main():
    set_seed()
    write_versions(RES)
    X, y = load_breast_cancer(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=SEED)
    models = {"LogisticRegression": LogisticRegression(max_iter=1000, random_state=SEED),
              "RandomForest": RandomForestClassifier(n_estimators=100, random_state=SEED)}
    acc, cost, budget = [], [], []
    for name, model in models.items():
        train_s = np.median(time_runs(lambda: model.fit(Xtr, ytr), 5))
        train_mem = peak_rss(lambda: model.fit(Xtr, ytr))
        one = Xte[:1]
        lat = 1000 * np.median(time_runs(lambda: model.predict(one), 100))
        inf_mem = peak_rss(lambda: [model.predict(one) for _ in range(100)])
        path = RES / f"model_{name}.joblib"
        joblib.dump(model, path)
        size = os.path.getsize(path)
        acc.append({"Model": name, "Accuracy": f"{model.score(Xte, yte):.4f}"})
        cost.append({"Model": name, "Training_Time_s": round(train_s, 4), "Inference_Latency_ms": round(lat, 4),
                     "Model_Size_Bytes": size, "Model_Size_KB": round(size / 1024, 2),
                     "Peak_Train_Memory_MB": round(train_mem, 2), "Peak_Inference_Memory_MB": round(inf_mem, 2)})
        budget.append({"Model": name, **{t: fits(t, inf_mem, lat, size / 1024) for t in ("Cloud", "Edge", "Mobile", "TinyML")}})
    for rows, f in ((acc, "baseline_accuracy.csv"), (cost, "system_costs.csv"), (budget, "deployment_fit.csv")):
        df = pd.DataFrame(rows)
        df.to_csv(RES / f, index=False)
        print(df.to_string(), "\n")


if __name__ == "__main__":
    main()
