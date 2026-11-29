"""
Code Klyro Master - Step 5a: stress-test the LightGBM model.

Check 1 - TIME-BASED TEST: train only on early weeks, test on later weeks the model has never seen.
          Learners are split too (train learners only in training, test learners only in testing).
          A 5-week gap is left between the two periods, because a label at snapshot S looks 30 days ahead.
Check 2 - RECENCY BANDS: how well does the model rank learners who are 0-3, 4-7, 8-14, 15-21 days silent?
          Learners silent 14 days or fewer are the ones a mentor can still reach in time.

Reuses prepare()/report() from 04b_train_lightgbm.py (same folder).

Usage:
    python notebooks/05a_time_check_and_bands.py
"""
import argparse
import importlib.util
import json
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import average_precision_score, roc_auc_score

spec = importlib.util.spec_from_file_location("m04b", Path(__file__).with_name("04b_train_lightgbm.py"))
m04b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m04b)

TRAIN_END = pd.Timestamp("2026-07-19")     # last training snapshot
TEST_START = pd.Timestamp("2026-08-23")    # first test snapshot (>30 days after TRAIN_END -> no label overlap)


def main(proc, horizon):
    proc = Path(proc)
    f = pd.read_parquet(proc / f"features_{horizon}d.parquet")
    tr = f[~f.is_scoring].copy()
    tr["y"] = tr.dropout_30d.astype(int)
    tr = tr.merge(pd.read_parquet(proc / "learner_split.parquet"), on="learner_id", how="left")
    meta = json.load(open("model/lgbm_30d_meta.json"))
    cats = meta["categories"]

    # ---------------- Check 1: time-based ----------------
    a = (tr.split == "train") & (tr.snapshot_date <= TRAIN_END)
    v = (tr.split == "valid") & (tr.snapshot_date <= TRAIN_END)
    t = (tr.split == "test") & (tr.snapshot_date >= TEST_START)
    print("time-split rows | train:", int(a.sum()), "| valid:", int(v.sum()), "| test (late weeks):", int(t.sum()))
    print("positive rate | train:", round(tr.y[a].mean(), 4), "| test:", round(tr.y[t].mean(), 4))

    drop = ["y", "split"]
    Xa, _ = m04b.prepare(tr[a].drop(columns=drop), cats)
    Xv, _ = m04b.prepare(tr[v].drop(columns=drop), cats)
    Xt, _ = m04b.prepare(tr[t].drop(columns=drop), cats)

    timed = lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.05, num_leaves=63, min_child_samples=100,
                               subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                               random_state=42, n_jobs=-1, verbose=-1)
    timed.fit(Xa, tr.y[a], eval_set=[(Xv, tr.y[v])], eval_metric="average_precision",
              callbacks=[lgb.early_stopping(100, first_metric_only=True, verbose=False)])
    print("trees used:", timed.best_iteration_)

    p_time = timed.predict_proba(Xt)[:, 1]
    rec_t = tr.loc[t, "days_since_last_activity"]
    r_time = m04b.report("TIME-SPLIT model (trained on early weeks) - late-week test", tr.y[t], p_time, rec_t)

    # Original Step-4b model on exactly the same rows (it saw these learners' calendar period in training)
    orig = lgb.Booster(model_file="model/lgbm_30d.txt")
    p_orig = orig.predict(Xt[meta["features"]])
    r_orig = m04b.report("ORIGINAL 4b model - same late-week rows", tr.y[t], p_orig, rec_t)

    # ---------------- Check 2: recency bands (original model, all test rows) ----------------
    te = tr.split == "test"
    Xte, _ = m04b.prepare(tr[te].drop(columns=drop), cats)
    p = orig.predict(Xte[meta["features"]])
    d = tr.loc[te, ["days_since_last_activity", "y"]].copy()
    d["p"] = p
    d["band"] = pd.cut(d.days_since_last_activity, [-1, 3, 7, 14, 21, 10_000],
                       labels=["0-3 days", "4-7 days", "8-14 days", "15-21 days", "21+ days"])
    print("\n=== PERFORMANCE BY DAYS SILENT (test learners, all weeks) ===")
    rows = []
    for b, g in d.groupby("band", observed=True):
        k = max(int(len(g) * 0.10), 1)
        top = g.sort_values("p", ascending=False).head(k)
        ok = g.y.nunique() > 1
        rows.append({"band": b, "rows": len(g), "dropout rate": round(g.y.mean(), 3),
                     "ROC-AUC": round(roc_auc_score(g.y, g.p), 3) if ok else np.nan,
                     "PR-AUC": round(average_precision_score(g.y, g.p), 3) if ok else np.nan,
                     "precision top10% in band": round(top.y.mean(), 3)})
    print(pd.DataFrame(rows).to_string(index=False))

    # Early warning: of the learners who go on to drop out, how many are flagged while still reachable?
    cut = np.quantile(d.p, 0.90)
    flagged = d.p >= cut
    pos = d[d.y == 1]
    print(f"\n=== EARLY WARNING (flag = top 10% of risk scores, cut-off score {cut:.2f}) ===")
    for name, m in [("silent <=14 days (still reachable)", pos.days_since_last_activity <= 14),
                    ("silent 15-21 days (almost gone)", (pos.days_since_last_activity > 14))]:
        g = pos[m]
        print(f"dropouts {name:38s}: {len(g):6d} | flagged: {flagged[g.index].mean():.1%}")

    Path("model").mkdir(exist_ok=True)
    json.dump({"time_split": r_time, "original_same_rows": r_orig, "bands": rows},
              open("model/stress_test_metrics.json", "w"), indent=2, default=str)
    print("\nsaved: model/stress_test_metrics.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--proc", default="data/processed")
    ap.add_argument("--horizon", type=int, default=30)
    x = ap.parse_args()
    main(x.proc, x.horizon)
