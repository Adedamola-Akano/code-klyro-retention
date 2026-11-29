"""
Code Klyro Master - Step 8a: final test report + fairness checks.

Part 1 - FINAL TEST REPORT on the held-out TEST learners (never used for training or tuning):
         ROC-AUC, PR-AUC, Brier score, and precision/recall at the Priority cut (top 10% of risk scores),
         plus a calibration table (predicted vs actual risk by decile).
Part 2 - FAIRNESS CHECKS: the same measures for each group (pathway, learner type, country,
         prior experience, acquisition channel, organisation vs individual, has a mentor).
         For each group we compare, at the SAME Priority cut-off:
           flag rate   - share of the group's learner-weeks flagged as Priority
           recall      - share of the group's real dropouts that were flagged (equal opportunity)
           precision   - share of flagged learners who really dropped out
           calibration - mean predicted vs actual dropout rate
         Groups with recall more than 10 points away from the overall figure, or a flag rate outside
         0.8x-1.25x of the overall figure, are marked for review. These are screening rules of thumb, not
         legal tests. A flag means "look at this", not "the model is unfair".

Usage:
    python notebooks/08a_fairness_and_final_report.py [--priority-pct 10]
"""
import argparse
import importlib.util
import json
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

spec = importlib.util.spec_from_file_location(
    "m04b", Path(__file__).with_name("04b_train_lightgbm.py"))
m04b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m04b)

MIN_LEARNERS = 300          # groups smaller than this are reported but marked "small"
GROUPS = ["pathway_name", "learner_type", "country", "prior_experience", "acquisition_channel",
          "is_org_learner", "has_mentor"]


def group_row(name, level, d, cut, overall):
    y, p = d.y.values, d.p.values
    flagged = p >= cut
    ok = len(np.unique(y)) > 1
    row = {"group": name, "level": str(level), "learners": d.learner_id.nunique(), "rows": len(d),
           "actual rate": y.mean(), "predicted rate": p.mean(),
           "ROC-AUC": roc_auc_score(y, p) if ok else np.nan,
           "flag rate": flagged.mean(),
           "recall": (flagged & (y == 1)).sum() / max((y == 1).sum(), 1),
           "precision": (flagged & (y == 1)).sum() / max(flagged.sum(), 1)}
    row["flag rate ratio"] = row["flag rate"] / overall["flag rate"]
    row["recall gap (pts)"] = 100 * (row["recall"] - overall["recall"])
    row["review"] = ""
    if row["learners"] < MIN_LEARNERS:
        row["review"] = "small group - interpret with care"
    elif abs(row["recall gap (pts)"]) > 10 or not (0.8 <= row["flag rate ratio"] <= 1.25):
        row["review"] = "REVIEW"
    return row


def main(proc, horizon, priority_pct):
    proc = Path(proc)
    f = pd.read_parquet(proc / f"features_{horizon}d.parquet")
    tr = f[~f.is_scoring].copy()
    tr["y"] = tr.dropout_30d.astype(int)
    tr = tr.merge(pd.read_parquet(proc / "learner_split.parquet"),
                  on="learner_id", how="left")
    pw = pd.read_parquet(
        proc / "pathways.parquet")[["pathway_id", "pathway_name"]]
    tr = tr.merge(pw, on="pathway_id", how="left")

    meta = json.load(open("model/lgbm_30d_meta.json"))
    cats, feats = meta["categories"], meta["features"]
    booster = lgb.Booster(model_file="model/lgbm_30d_final.txt")

    te = tr[tr.split == "test"].copy()
    X, _ = m04b.prepare(te.drop(columns=["y", "split", "pathway_name"]), cats)
    te["p"] = booster.predict(X[feats])

    # ---------------- Part 1: final test report ----------------
    cut = float(np.quantile(te.p, 1 - priority_pct / 100))
    flagged = te.p >= cut
    pos = te.y == 1
    rep = {
        "test learners": int(te.learner_id.nunique()), "test rows": len(te),
        "ROC-AUC": roc_auc_score(te.y, te.p), "PR-AUC": average_precision_score(te.y, te.p),
        "Brier score": brier_score_loss(te.y, te.p),
        "Brier score of a no-skill model (always predict the average)": brier_score_loss(te.y, np.full(len(te), te.y.mean())),
        f"Priority cut-off score (top {priority_pct:g}%)": cut,
        f"precision at top {priority_pct:g}%": (flagged & pos).sum() / flagged.sum(),
        f"recall at top {priority_pct:g}%": (flagged & pos).sum() / pos.sum(),
        "lift at the Priority cut (precision / base rate)": ((flagged & pos).sum() / flagged.sum()) / te.y.mean(),
    }
    print("=== FINAL TEST REPORT (held-out test learners) ===")
    for k, v in rep.items():
        print(f"{k:62s} {v:,.3f}" if isinstance(
            v, float) else f"{k:62s} {v:,}")

    te["decile"] = pd.qcut(te.p.rank(method="first"), 10, labels=False) + 1
    cal = te.groupby("decile").agg(predicted=("p", "mean"),
                                   actual=("y", "mean"), rows=("y", "size")).round(3)
    print("\nCalibration by risk decile (10 = highest risk):")
    print(cal.T.to_string())

    # ---------------- Part 2: fairness ----------------
    overall = {"flag rate": flagged.mean(
    ), "recall": rep[f"recall at top {priority_pct:g}%"]}
    te["is_org_learner"] = te.is_org_learner.map(
        {True: "Organisation", False: "Individual"})
    te["has_mentor"] = te.has_mentor.map(
        {True: "Has mentor", False: "No mentor"})
    rows = []
    for g in GROUPS:
        for level, d in te.groupby(g, observed=True):
            rows.append(group_row(g, level, d, cut, overall))
    res = pd.DataFrame(rows)
    out = res.copy()
    for c in ["actual rate", "predicted rate", "ROC-AUC", "flag rate", "recall", "precision", "flag rate ratio"]:
        out[c] = out[c].round(3)
    out["recall gap (pts)"] = out["recall gap (pts)"].round(1)

    pd.set_option("display.width", 250, "display.max_rows", 200)
    print(
        f"\n=== FAIRNESS CHECK AT THE PRIORITY CUT (top {priority_pct:g}%) ===")
    print(
        f"overall: flag rate {overall['flag rate']:.3f} | recall {overall['recall']:.3f}\n")
    for g in GROUPS:
        print(out[out.group == g].drop(
            columns=["group", "rows"]).to_string(index=False), "\n")

    rev = out[out.review == "REVIEW"]
    print("GROUPS MARKED FOR REVIEW:", "none" if rev.empty else "")
    if not rev.empty:
        print(rev[["group", "level", "learners", "actual rate", "predicted rate", "recall", "recall gap (pts)",
                   "flag rate ratio"]].to_string(index=False))

    Path("model").mkdir(exist_ok=True)
    out.to_csv("model/fairness_by_group.csv", index=False)
    json.dump({k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in rep.items()},
              open("model/final_test_report.json", "w"), indent=2)
    cal.to_csv("model/calibration_by_decile.csv")
    print("\nsaved: model/final_test_report.json, model/calibration_by_decile.csv, model/fairness_by_group.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--proc", default="data/processed")
    ap.add_argument("--horizon", type=int, default=30)
    ap.add_argument("--priority-pct", type=float, default=10)
    a = ap.parse_args()
    main(a.proc, a.horizon, a.priority_pct)
