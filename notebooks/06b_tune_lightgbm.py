"""
Code Klyro Master - Step 6b: tune LightGBM with a small random search.

- Each trial trains on the TRAIN learners and is scored on the VALIDATION learners (PR-AUC).
- The TEST learners are touched exactly once, at the end, for the winning setting only.
- The tuned model replaces the Step 4b model only if it is clearly better on validation.

Usage:
    python notebooks/06b_tune_lightgbm.py [--trials 8]
"""
import argparse
import importlib.util
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb

spec = importlib.util.spec_from_file_location("m04b", Path(__file__).with_name("04b_train_lightgbm.py"))
m04b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m04b)

SPACE = {
    "num_leaves": [15, 31, 63, 127],
    "min_child_samples": [50, 100, 200, 400],
    "colsample_bytree": [0.5, 0.7, 0.8, 1.0],
    "subsample": [0.6, 0.8, 1.0],
    "reg_lambda": [0.0, 1.0, 5.0, 20.0],
}
DEFAULT = dict(num_leaves=63, min_child_samples=100, colsample_bytree=0.8, subsample=0.8, reg_lambda=1.0)
MIN_GAIN = 0.002   # tuned model must beat the default by at least this much validation PR-AUC


def fit(params, Xtr, ytr, Xva, yva):
    m = lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.05, subsample_freq=1,
                           random_state=42, n_jobs=-1, verbose=-1, **params)
    m.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="average_precision",
          callbacks=[lgb.early_stopping(100, first_metric_only=True, verbose=False)])
    score = m.best_score_["valid_0"]["average_precision"]
    return m, score


def main(proc, horizon, trials):
    proc = Path(proc)
    f = pd.read_parquet(proc / f"features_{horizon}d.parquet")
    tr = f[~f.is_scoring].copy()
    tr["y"] = tr.dropout_30d.astype(int)
    tr = tr.merge(pd.read_parquet(proc / "learner_split.parquet"), on="learner_id", how="left")
    meta = json.load(open("model/lgbm_30d_meta.json"))
    cats = meta["categories"]

    mtr, mva, mte = (tr.split == "train"), (tr.split == "valid"), (tr.split == "test")
    drop = ["y", "split"]
    Xtr = m04b.prepare(tr[mtr].drop(columns=drop), cats)[0]
    Xva = m04b.prepare(tr[mva].drop(columns=drop), cats)[0]
    Xte = m04b.prepare(tr[mte].drop(columns=drop), cats)[0]
    ytr, yva, yte = tr.y[mtr], tr.y[mva], tr.y[mte]

    rng = np.random.default_rng(42)
    configs = [DEFAULT] + [{k: v[rng.integers(len(v))] for k, v in SPACE.items()} for _ in range(trials)]
    rows, best = [], (None, -1, None)
    for i, p in enumerate(configs):
        t0 = time.time()
        m, s = fit(p, Xtr, ytr, Xva, yva)
        rows.append({"trial": "default" if i == 0 else i, **p, "trees": m.best_iteration_,
                     "valid PR-AUC": round(s, 4), "secs": round(time.time() - t0)})
        print(f"trial {rows[-1]['trial']!s:>7}: valid PR-AUC {s:.4f} | trees {m.best_iteration_} | {p}", flush=True)
        if s > best[1]:
            best = (m, s, p)

    print("\n=== ALL TRIALS (sorted by validation PR-AUC) ===")
    print(pd.DataFrame(rows).sort_values("valid PR-AUC", ascending=False).to_string(index=False))

    default_score = rows[0]["valid PR-AUC"]
    model, score, params = best
    use_tuned = score - default_score >= MIN_GAIN
    print(f"\ndefault validation PR-AUC {default_score:.4f} | best {score:.4f} | gain {score - default_score:+.4f}")
    print("DECISION:", "use the TUNED model" if use_tuned else
          f"gain is below {MIN_GAIN}, keep the original 4b model (tuning adds nothing meaningful)")

    final_params = params if use_tuned else DEFAULT
    if not use_tuned:
        model, _ = fit(DEFAULT, Xtr, ytr, Xva, yva)

    res = m04b.report("FINAL LightGBM - test (touched once)", yte, model.predict_proba(Xte)[:, 1],
                      tr.loc[mte, "days_since_last_activity"])
    Path("model").mkdir(exist_ok=True)
    model.booster_.save_model("model/lgbm_30d_final.txt")
    json.dump({"params": {k: float(v) if isinstance(v, (float, np.floating)) else int(v) for k, v in final_params.items()},
               "tuned": bool(use_tuned), "trees": int(model.best_iteration_),
               "valid_pr_auc": round(float(score if use_tuned else default_score), 4), "test": res},
              open("model/lgbm_30d_final_info.json", "w"), indent=2)
    print("\nsaved: model/lgbm_30d_final.txt and model/lgbm_30d_final_info.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--proc", default="data/processed")
    ap.add_argument("--horizon", type=int, default=30)
    ap.add_argument("--trials", type=int, default=8)
    a = ap.parse_args()
    main(a.proc, a.horizon, a.trials)
