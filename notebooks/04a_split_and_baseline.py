"""
Code Klyro Master - Step 4a: learner-level train/validation/test split + baseline model.

Split rule: whole LEARNERS go to one side only (70% train / 15% validation / 15% test), so the model
is never tested on a person it has already seen in training. The split is saved so every later
step (gradient boosting, SHAP, the Streamlit app) uses the same one.

Baseline: logistic regression. It is deliberately simple - it sets the bar a better model must beat.

Usage:
    python notebooks/04a_split_and_baseline.py
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
ID_COLS = ["enrollment_id", "learner_id", "enrolled_date", "snapshot_date", "dropout_30d", "is_scoring"]
CAT_COLS = ["pathway_id", "learner_type", "acquisition_channel", "prior_experience", "country", "org_industry"]
BOOL_COLS = ["no_activity_yet", "weekly_hours_goal_missing", "has_mentor", "is_org_learner", "multi_pathway_learner"]


def make_split(learner_ids):
    rng = np.random.default_rng(SEED)
    ids = np.array(sorted(learner_ids))
    rng.shuffle(ids)
    n = len(ids)
    split = pd.Series("train", index=ids)
    split.iloc[int(n * 0.70):int(n * 0.85)] = "valid"
    split.iloc[int(n * 0.85):] = "test"
    return split.rename("split").rename_axis("learner_id").reset_index()


def prepare(df):
    X = df.drop(columns=[c for c in ID_COLS if c in df.columns]).copy()
    for c in BOOL_COLS:
        X[c] = X[c].astype(float)
    for c in CAT_COLS:
        X[c] = X[c].fillna("Unknown").astype(str)
    num = [c for c in X.columns if c not in CAT_COLS]
    X[num] = X[num].replace([np.inf, -np.inf], np.nan).astype(float)
    return X, num


def report(name, y, p, recency):
    thr = 0.5
    out = {
        "ROC-AUC": roc_auc_score(y, p),
        "PR-AUC": average_precision_score(y, p),
        "accuracy@0.5": accuracy_score(y, p >= thr),
        "precision@0.5": precision_score(y, p >= thr, zero_division=0),
        "recall@0.5": recall_score(y, p >= thr, zero_division=0),
    }
    order = np.argsort(-p)
    for q in (0.05, 0.10):
        k = int(len(y) * q)
        top = y.values[order[:k]]
        out[f"precision@top{int(q*100)}%"] = top.mean()
        out[f"recall@top{int(q*100)}%"] = top.sum() / y.sum()
    early = (recency <= 14).values            # the band where a mentor can still change the outcome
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

    split = make_split(tr.learner_id.unique())
    split.to_parquet(proc / "learner_split.parquet", index=False)
    tr = tr.merge(split, on="learner_id", how="left")

    print("rows per split:", tr.split.value_counts().to_dict())
    print("learners per split:", tr.groupby("split").learner_id.nunique().to_dict())
    print("positive rate per split:", tr.groupby("split").y.mean().round(4).to_dict())
    overlap = set(tr[tr.split == "train"].learner_id) & set(tr[tr.split == "test"].learner_id)
    print("learners in BOTH train and test (must be 0):", len(overlap))

    X, num = prepare(tr.drop(columns=["y", "split"]))
    Xtr, ytr = X[tr.split == "train"], tr.y[tr.split == "train"]

    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=50), CAT_COLS),
    ])
    model = Pipeline([("pre", pre), ("lr", LogisticRegression(max_iter=2000, C=1.0))])
    model.fit(Xtr, ytr)

    print("\nMajority-class accuracy (always predict 'stays'):",
          round(1 - tr[tr.split == "train"].y.mean(), 3))

    results = {}
    for name in ("valid", "test"):
        m = tr.split == name
        p = model.predict_proba(X[m])[:, 1]
        results[name] = report(f"Logistic regression - {name}", tr.y[m], p, tr.loc[m, "days_since_last_activity"])

    # Simple rule benchmark: rank learners by days since last activity alone
    m = tr.split == "test"
    rule = tr.loc[m, "days_since_last_activity"].clip(upper=21).values.astype(float) / 21  # scaled to 0-1
    results["rule_only_test"] = report("RULE ONLY (days since last activity) - test", tr.y[m], rule,
                                       tr.loc[m, "days_since_last_activity"])

    Path("model").mkdir(exist_ok=True)
    json.dump(results, open("model/baseline_metrics.json", "w"), indent=2)
    print("\nsaved: model/baseline_metrics.json and", proc / "learner_split.parquet")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--proc", default="data/processed")
    ap.add_argument("--horizon", type=int, default=30)
    a = ap.parse_args()
    main(a.proc, a.horizon)
