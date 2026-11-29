"""
Code Klyro Master - Step 6a: random forest on the same learner-level split, compared with
the logistic baseline (Step 4a) and LightGBM (Step 4b).

Reuses prepare()/report() from 04b_train_lightgbm.py (same folder).

Usage:
    python notebooks/06a_random_forest.py
"""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import importlib.util

spec = importlib.util.spec_from_file_location("m04b", Path(__file__).with_name("04b_train_lightgbm.py"))
m04b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m04b)


def for_forest(X):
    """Random forest needs plain numbers: category -> code, missing -> a clear 'none yet' value."""
    X = X.copy()
    for c in m04b.CAT_COLS:
        X[c] = X[c].cat.codes
    for c in X.columns:
        if c in m04b.CAT_COLS:
            continue
        X[c] = X[c].fillna(9999 if c.startswith("days_since") else -1)
    return X


def main(proc, horizon):
    proc = Path(proc)
    f = pd.read_parquet(proc / f"features_{horizon}d.parquet")
    tr = f[~f.is_scoring].copy()
    tr["y"] = tr.dropout_30d.astype(int)
    tr = tr.merge(pd.read_parquet(proc / "learner_split.parquet"), on="learner_id", how="left")
    cats = json.load(open("model/lgbm_30d_meta.json"))["categories"]

    mtr, mva, mte = (tr.split == "train"), (tr.split == "valid"), (tr.split == "test")
    drop = ["y", "split"]
    Xtr = for_forest(m04b.prepare(tr[mtr].drop(columns=drop), cats)[0])
    Xva = for_forest(m04b.prepare(tr[mva].drop(columns=drop), cats)[0])
    Xte = for_forest(m04b.prepare(tr[mte].drop(columns=drop), cats)[0])

    t0 = time.time()
    rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=20, max_features="sqrt",
                                n_jobs=-1, random_state=42)
    rf.fit(Xtr, tr.y[mtr])
    print(f"random forest trained in {time.time() - t0:.0f} seconds")

    results = {
        "valid": m04b.report("Random forest - valid", tr.y[mva], rf.predict_proba(Xva)[:, 1],
                             tr.loc[mva, "days_since_last_activity"]),
        "test": m04b.report("Random forest - test", tr.y[mte], rf.predict_proba(Xte)[:, 1],
                            tr.loc[mte, "days_since_last_activity"]),
    }

    base = json.load(open("model/baseline_metrics.json"))["test"]
    lgbm = json.load(open("model/lgbm_metrics.json"))["test"]
    print("\n=== TEST SET: all three models ===")
    print(f"{'metric':40s} {'logistic':>9s} {'forest':>9s} {'lightgbm':>9s}")
    for k, v in results["test"].items():
        print(f"{k:40s} {base[k]:9.3f} {v:9.3f} {lgbm[k]:9.3f}")

    imp = pd.Series(rf.feature_importances_, index=Xtr.columns).sort_values(ascending=False)
    print("\nTop 10 random-forest features (importance, %):")
    print((100 * imp.head(10)).round(1).to_string())

    Path("model").mkdir(exist_ok=True)
    json.dump(results, open("model/rf_metrics.json", "w"), indent=2)
    print("\nsaved: model/rf_metrics.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--proc", default="data/processed")
    ap.add_argument("--horizon", type=int, default=30)
    a = ap.parse_args()
    main(a.proc, a.horizon)
