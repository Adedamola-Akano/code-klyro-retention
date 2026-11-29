"""
Code Klyro Master - Step 4b: gradient boosting (LightGBM) vs the Step 4a baseline.

Uses the SAME learner-level split saved in Step 4a (data/processed/learner_split.parquet).
Early stopping uses the validation set; the test set is only used for the final comparison.

Usage:
    python notebooks/04b_train_lightgbm.py
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score, precision_score, recall_score

ID_COLS = ["enrollment_id", "learner_id", "enrolled_date", "snapshot_date", "dropout_30d", "is_scoring"]
CAT_COLS = ["pathway_id", "learner_type", "acquisition_channel", "prior_experience", "country", "org_industry"]
BOOL_COLS = ["no_activity_yet", "weekly_hours_goal_missing", "has_mentor", "is_org_learner", "multi_pathway_learner"]


def prepare(df, categories=None):
    X = df.drop(columns=[c for c in ID_COLS if c in df.columns]).copy()
    for c in BOOL_COLS:
        X[c] = X[c].astype(float)
    num = [c for c in X.columns if c not in CAT_COLS]
    X[num] = X[num].replace([np.inf, -np.inf], np.nan).astype(float)   # LightGBM handles NaN itself
    cats = categories or {c: sorted(X[c].fillna("Unknown").astype(str).unique()) for c in CAT_COLS}
    for c in CAT_COLS:
        X[c] = pd.Categorical(X[c].fillna("Unknown").astype(str), categories=cats[c])
    return X, cats


def report(name, y, p, recency):
    out = {
        "ROC-AUC": roc_auc_score(y, p),
        "PR-AUC": average_precision_score(y, p),
        "accuracy@0.5": accuracy_score(y, p >= 0.5),
        "precision@0.5": precision_score(y, p >= 0.5, zero_division=0),
        "recall@0.5": recall_score(y, p >= 0.5, zero_division=0),
    }
    order = np.argsort(-p)
    for q in (0.05, 0.10):
        k = int(len(y) * q)
        top = y.values[order[:k]]
        out[f"precision@top{int(q*100)}%"] = top.mean()
        out[f"recall@top{int(q*100)}%"] = top.sum() / y.sum()
    early = (recency <= 14).values
    out["ROC-AUC (learners <=14 days silent)"] = roc_auc_score(y[early], p[early])
    out["PR-AUC (learners <=14 days silent)"] = average_precision_score(y[early], p[early])
    print(f"\n--- {name} ---")
    for k, v in out.items():
        print(f"{k:40s} {v:.3f}")
    return {k: round(float(v), 4) for k, v in out.items()}


def main(proc, horizon):
    proc = Path(proc)
    f = pd.read_parquet(proc / f"features_{horizon}d.parquet")
    tr = f[~f.is_scoring].copy()
    tr["y"] = tr.dropout_30d.astype(int)
    tr = tr.merge(pd.read_parquet(proc / "learner_split.parquet"), on="learner_id", how="left")

    mtr, mva, mte = (tr.split == "train"), (tr.split == "valid"), (tr.split == "test")
    Xtr, cats = prepare(tr[mtr].drop(columns=["y", "split"]))
    Xva, _ = prepare(tr[mva].drop(columns=["y", "split"]), cats)
    Xte, _ = prepare(tr[mte].drop(columns=["y", "split"]), cats)
    ytr, yva, yte = tr.y[mtr], tr.y[mva], tr.y[mte]

    model = lgb.LGBMClassifier(
        n_estimators=2000, learning_rate=0.05, num_leaves=63, min_child_samples=100,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
        random_state=42, n_jobs=-1, verbose=-1,
    )
    model.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="average_precision",
              callbacks=[lgb.early_stopping(100, first_metric_only=True, verbose=False)])
    print("trees used (early stopping):", model.best_iteration_)

    results = {}
    results["valid"] = report("LightGBM - valid", yva, model.predict_proba(Xva)[:, 1],
                              tr.loc[mva, "days_since_last_activity"])
    results["test"] = report("LightGBM - test", yte, model.predict_proba(Xte)[:, 1],
                             tr.loc[mte, "days_since_last_activity"])

    # Side-by-side with the baseline saved in Step 4a
    try:
        base = json.load(open("model/baseline_metrics.json"))["test"]
        print("\n=== TEST SET: baseline vs LightGBM ===")
        print(f"{'metric':40s} {'logistic':>9s} {'lightgbm':>9s}")
        for k, v in results["test"].items():
            print(f"{k:40s} {base[k]:9.3f} {v:9.3f}")
    except FileNotFoundError:
        pass

    imp = pd.Series(model.booster_.feature_importance("gain"), index=Xtr.columns)
    imp = (100 * imp / imp.sum()).sort_values(ascending=False)
    print("\nTop 15 features (share of total gain, %):")
    print(imp.head(15).round(1).to_string())

    Path("model").mkdir(exist_ok=True)
    model.booster_.save_model("model/lgbm_30d.txt")
    json.dump({"categories": cats, "features": list(Xtr.columns)}, open("model/lgbm_30d_meta.json", "w"), indent=2)
    json.dump(results, open("model/lgbm_metrics.json", "w"), indent=2)
    imp.round(3).to_csv("model/lgbm_feature_importance.csv", header=["gain_pct"])
    print("\nsaved: model/lgbm_30d.txt, lgbm_30d_meta.json, lgbm_metrics.json, lgbm_feature_importance.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--proc", default="data/processed")
    ap.add_argument("--horizon", type=int, default=30)
    a = ap.parse_args()
    main(a.proc, a.horizon)
