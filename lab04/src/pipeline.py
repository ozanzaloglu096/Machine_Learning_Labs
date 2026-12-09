"""Lab 4: reproducible, leakage-free data pipeline for UCI Adult. Run: python lab04/src/pipeline.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import hashlib

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common.utils import SEED, set_seed, write_versions

RES = Path(__file__).resolve().parents[1] / "results"
NUM = ["age", "fnlwgt", "education-num", "capital-gain", "capital-loss", "hours-per-week"]
CAT = ["workclass", "education", "marital-status", "occupation", "relationship", "race", "sex", "native-country"]
RANGES = {"age": (17, 90), "hours-per-week": (1, 99), "capital-gain": (0, 99999), "capital-loss": (0, 4356)}


def ingest():
    df = fetch_openml(name="adult", version=2, as_frame=True).frame.rename(columns={"class": "income"})
    assert df.shape == (48842, 15), df.shape
    return df


def validate(df):
    """Report problems only; no row is dropped or changed here."""
    rep = []
    for c in NUM:
        v = pd.to_numeric(df[c], errors="coerce")
        rep.append((c, "type int", int((v.isna() & df[c].notna()).sum() + (v.dropna() % 1 != 0).sum())))
        if c in RANGES:
            lo, hi = RANGES[c]
            rep.append((c, f"range {lo}-{hi}", int(((v < lo) | (v > hi)).sum())))
    for c in CAT + ["income"]:
        rep.append((c, "type category", int(not isinstance(df[c].dtype, pd.CategoricalDtype))))
    for c in NUM + CAT + ["income"]:
        rep.append((c, "missing ('?' or null)", int((df[c].isna() | (df[c].astype(str).str.strip() == "?")).sum())))
    rep.append(("(all columns)", "exact duplicate rows (beyond the first)", int(df.duplicated().sum())))
    return pd.DataFrame(rep, columns=["column", "check", "count"])


def conflict_audit(df):
    feats = NUM + CAT
    key = pd.Series(["|".join(map(str, r)) for r in df[feats].itertuples(index=False)], index=df.index)
    labels = df["income"].astype(str).groupby(key).nunique()
    bad = labels[labels > 1].index
    return len(bad), int(key.isin(bad).sum())


def row_review(df):
    """50 random rows with rule-based flags for values that are impossible under the data dictionary."""
    s = df.sample(50, random_state=SEED).copy()
    rel, mar, sex = (s[c].astype(str) for c in ("relationship", "marital-status", "sex"))
    flags = pd.DataFrame({
        "out_of_range": pd.concat([(s[c] < lo) | (s[c] > hi) for c, (lo, hi) in RANGES.items()], axis=1).any(axis=1),
        "husband_not_male": (rel == "Husband") & (sex != "Male"),
        "wife_not_female": (rel == "Wife") & (sex != "Female"),
        "spouse_not_married": rel.isin(["Husband", "Wife"]) & ~mar.str.startswith("Married"),
        "gain_and_loss": (s["capital-gain"] > 0) & (s["capital-loss"] > 0),
        "too_young_for_degree": (s["education-num"] >= 13) & (s["age"] < 19)})
    s["flags"] = flags.apply(lambda r: ";".join(flags.columns[r.to_numpy(bool)]), axis=1)
    return s


def clean_types(df):
    out = df.copy()
    for c in CAT:
        out[c] = out[c].astype(object).where(out[c].notna(), np.nan).replace("?", np.nan)
    out[NUM] = out[NUM].astype(float)
    return out


class Clipper:
    """Clip numeric columns to the 1st/99th percentile of the data it was fitted on."""

    def fit(self, X):
        self.lo, self.hi = X[NUM].quantile(0.01), X[NUM].quantile(0.99)
        return self

    def transform(self, X):
        out = X.copy()
        out[NUM] = out[NUM].clip(self.lo, self.hi, axis=1)
        return out


def derive(X):
    return X.assign(capital_net=X["capital-gain"] - X["capital-loss"], hours_per_age=X["hours-per-week"] / (X["age"] - 16))


def preprocessor(num):
    return ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), num),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), CAT)])


def main():
    set_seed()
    write_versions(RES)
    raw = ingest()
    print(f"rows {raw.shape[0]}, columns {raw.shape[1]}")
    rep = validate(raw)
    rep.to_csv(RES / "validation_report.csv", index=False)
    print(rep[rep["count"] > 0].to_string(index=False))
    groups, rows_bad = conflict_audit(raw)
    review = row_review(raw)
    review.to_csv(RES / "label_review_50_rows.csv")

    # Split first, so nothing below can learn from the test rows.
    y = (raw["income"].astype(str).str.strip().str.startswith(">50K")).astype(int)
    tr, te, ytr, yte = train_test_split(raw.drop(columns="income"), y, test_size=0.3, stratify=y, random_state=SEED)
    keep = ~tr.assign(income=ytr).duplicated()
    n_before = len(tr)
    tr, ytr = clean_types(tr[keep]), ytr[keep]
    te = clean_types(te)
    clip = Clipper().fit(tr)
    tr, te = clip.transform(tr), clip.transform(te)

    scores, saved = [], None
    for name, f, num in (("base features", lambda d: d, NUM), ("with derived features", derive, NUM + ["capital_net", "hours_per_age"])):
        pre = preprocessor(num)
        A, B = pre.fit_transform(f(tr)), pre.transform(f(te))
        pred = LogisticRegression(max_iter=2000, random_state=SEED).fit(A, ytr).predict(B)
        scores.append({"features": name, "columns_after_encoding": A.shape[1], "accuracy": round(accuracy_score(yte, pred), 4), "f1": round(f1_score(yte, pred), 4)})
        saved = (pre, A, B)
    pd.DataFrame(scores).to_csv(RES / "feature_comparison.csv", index=False)
    pre, A, B = saved
    joblib.dump({"preprocessor": pre, "clip_low": clip.lo.to_dict(), "clip_high": clip.hi.to_dict()}, RES / "preprocessor.joblib")

    h = hashlib.sha256()
    for part in (A, ytr, B, yte):       # rounded so the hash does not depend on the last float bits
        h.update(np.ascontiguousarray(np.round(np.asarray(part, dtype=np.float64), 6) + 0.0).tobytes())
    cfg = {"dataset": "adult", "openml_version": 2, "test_size": 0.3, "random_state": SEED, "clip_percentiles": [1, 99],
           "raw_rows": len(raw), "raw_columns": raw.shape[1], "train_rows_before_dedup": n_before, "train_rows": len(tr),
           "test_rows": len(te), "features_after_encoding": int(A.shape[1]), "label_conflict_groups": groups,
           "label_conflict_rows": rows_bad, "reviewed_rows_flagged": int((review["flags"] != "").sum()),
           "positive_rate": round(float(y.mean()), 4), "sha256": h.hexdigest()}
    (RES / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(pd.DataFrame(scores).to_string(index=False), "\n", yaml.safe_dump(cfg, sort_keys=False))


if __name__ == "__main__":
    main()
