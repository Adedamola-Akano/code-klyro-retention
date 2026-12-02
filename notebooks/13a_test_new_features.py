"""
Code Klyro Master - Step 13a: do two unused files improve the model?

  Projects.json          learner project submissions (submitted_at, review_status, rubric_score)
  Onboarding_Tasks.json  the CLIENT's onboarding plan: 15 tasks per organisation with planned and actual dates

New inputs are built point-in-time (only records dated BEFORE each snapshot date):
  project activity  : submissions, resubmissions (submissions beyond the first per module), days since last submission
  project reviews   : average and latest rubric score, revision requests  (assumed known at submission - a small
                      leakage risk, so kept as a separate group to show its effect)
  onboarding        : share of tasks done, overdue tasks, mean delay, go-live status and delay, welcome-communications
                      and single-sign-on delay - from task DATES, never from the final status. Organisation learners only.

Each candidate set is trained exactly like the final model (same split, settings and seed) and compared with the
current inputs. A set is worth adopting only if validation PR-AUC rises by at least 0.002 (the same bar used for tuning).
The test learners are only used to report the final comparison.

Output: model/new_feature_test.json and data/processed/features_extra_30d.parquet (the new columns, ready to merge).

Usage:
    python notebooks/13a_test_new_features.py --raw data/raw
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import average_precision_score, roc_auc_score

spec = importlib.util.spec_from_file_location(
    "m04b", Path(__file__).with_name("04b_train_lightgbm.py"))
m04b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m04b)

MIN_GAIN = 0.002
PROJ_ACTIVITY = ["proj_submissions",
                 "proj_resubmissions", "days_since_last_project"]
PROJ_REVIEWS = ["proj_avg_rubric",
                "proj_last_rubric", "proj_revision_requests"]
ONBOARDING = ["onb_tasks_done_share", "onb_overdue_tasks", "onb_mean_delay_days", "onb_live", "onb_days_since_golive",
              "onb_golive_delay_days", "onb_welcome_delay_days", "onb_sso_delay_days"]


def project_feats(P, S):
    d = P[P.ts < S]
    g = d.groupby(["learner_id", "pathway_id"])
    out = g.agg(proj_submissions=("project_id", "size"), n_mod=("module_id", "nunique"), last_ts=("ts", "max"),
                proj_avg_rubric=("rubric_score", "mean"), proj_revision_requests=("revision", "sum")).reset_index()
    last = (d.dropna(subset=["rubric_score"]).sort_values("ts").groupby(["learner_id", "pathway_id"])
            .rubric_score.last().rename("proj_last_rubric").reset_index())
    out = out.merge(last, on=["learner_id", "pathway_id"], how="left")
    out["proj_resubmissions"] = out.proj_submissions - out.n_mod
    out["days_since_last_project"] = (S - out.last_ts).dt.days
    return out[["learner_id", "pathway_id"] + PROJ_ACTIVITY + PROJ_REVIEWS]


def onboarding_feats(O, S):
    O = O.copy()
    O["done"] = O.actual_end.notna() & (O.actual_end < S)
    O["overdue"] = (O.planned_end < S) & ~O.done
    O["delay"] = (O.actual_end - O.planned_end).dt.days.where(O.done)
    g = O.groupby("org_id")
    out = pd.DataFrame({"onb_tasks_done_share": g.done.mean(), "onb_overdue_tasks": g.overdue.sum(),
                        "onb_mean_delay_days": g.delay.mean()})
    gl = O[O.task_name == "Go-live"].set_index("org_id")
    out["onb_live"] = gl.done.astype(float)
    out["onb_days_since_golive"] = (S - gl.actual_end).dt.days.where(gl.done)
    out["onb_golive_delay_days"] = gl.delay
    out["onb_welcome_delay_days"] = O[O.task_name ==
                                      "Learner welcome communications"].set_index("org_id").delay
    out["onb_sso_delay_days"] = O[O.task_name ==
                                  "Configure access and single sign-on"].set_index("org_id").delay
    return out.reset_index()


def metrics(y, p, recency):
    order = np.argsort(-p)
    k = int(len(y) * 0.10)
    top = y.values[order[:k]]
    early = (recency <= 14).values
    return {"ROC-AUC": roc_auc_score(y, p), "PR-AUC": average_precision_score(y, p),
            "precision@top10%": top.mean(), "recall@top10%": top.sum() / y.sum(),
            "ROC-AUC (<=14 days silent)": roc_auc_score(y[early], p[early])}


def main(proc, raw, model_dir):
    proc, raw, model_dir = Path(proc), Path(raw), Path(model_dir)
    f = pd.read_parquet(proc / "features_30d.parquet")
    base = pd.read_parquet(
        proc / "enrollment_base.parquet")[["enrollment_id", "org_id"]]
    mods = pd.read_parquet(
        proc / "modules.parquet")[["module_id", "pathway_id"]]
    meta = json.load(open(model_dir / "lgbm_30d_meta.json"))
    cats, feats = meta["categories"], meta["features"]

    P = pd.DataFrame(json.load(open(raw / "Projects.json")))
    P["ts"] = pd.to_datetime(P.submitted_at, utc=True).dt.tz_localize(None)
    P["revision"] = (P.review_status == "revision requested").astype(int)
    P = P.merge(mods, on="module_id", how="left")
    O = pd.DataFrame(json.load(open(raw / "Onboarding_Tasks.json")))
    for c in ["planned_start", "planned_end", "actual_start", "actual_end"]:
        O[c] = pd.to_datetime(O[c])

    # ---------------- build the new columns for every snapshot date ----------------
    key = f[["enrollment_id", "learner_id", "pathway_id", "snapshot_date"]].merge(
        base, on="enrollment_id", how="left")
    parts = []
    for S, rows in key.groupby("snapshot_date"):
        r = rows.merge(project_feats(P, S), on=[
                       "learner_id", "pathway_id"], how="left")
        r = r.merge(onboarding_feats(O, S), on="org_id", how="left")
        parts.append(r)
        print("built", S.date(), len(r), flush=True)
    extra = pd.concat(parts, ignore_index=True)
    for c in ["proj_submissions", "proj_resubmissions", "proj_revision_requests"]:
        extra[c] = extra[c].fillna(0)
    new_cols = PROJ_ACTIVITY + PROJ_REVIEWS + ONBOARDING
    extra[["enrollment_id", "snapshot_date"] +
          new_cols].to_parquet(proc / "features_extra_30d.parquet", index=False)

    # ---------------- training rows ----------------
    tr = f[~f.is_scoring].merge(extra[["enrollment_id", "snapshot_date"] +
                                new_cols], on=["enrollment_id", "snapshot_date"], how="left")
    tr["y"] = tr.dropout_30d.astype(int)
    tr = tr.merge(pd.read_parquet(proc / "learner_split.parquet"),
                  on="learner_id", how="left")
    tr["is_org"] = tr.is_org_learner

    print("\ncoverage of new inputs in training rows: projects submitted by %.1f%% | organisation learners %.1f%%"
          % (100 * (tr.proj_submissions > 0).mean(), 100 * tr.is_org.mean()))

    # ---------------- quick direction check (dropout rate by group) ----------------
    print("\n=== DIRECTION CHECK (30-day dropout rate) ===")
    has = tr[tr.proj_submissions > 0]
    rs = pd.cut(has.proj_resubmissions,
                [-1, 0, 1, 100], labels=["0", "1", "2+"])
    print("by resubmissions (learners with a project):\n", has.groupby(
        rs, observed=True).y.agg(rows="size", rate=lambda x: round(x.mean(), 3)).to_string())
    org = tr[tr.is_org & tr.onb_mean_delay_days.notna()]
    q = pd.qcut(org.onb_mean_delay_days, 4, duplicates="drop")
    print("\nby client's mean onboarding delay so far (organisation learners, quartiles):\n",
          org.groupby(q, observed=True).y.agg(rows="size", rate=lambda x: round(x.mean(), 3)).to_string())
    live = tr[tr.is_org]
    print("\nby client live at snapshot (organisation learners):\n",
          live.groupby(live.onb_live.fillna(-1)).y.agg(rows="size", rate=lambda x: round(x.mean(), 3)).to_string())

    # ---------------- compare candidate input sets ----------------
    drop = ["y", "split", "is_org"]
    X, _ = m04b.prepare(tr.drop(columns=drop), cats)
    mtr, mva, mte = (tr.split == "train").values, (tr.split ==
                                                   "valid").values, (tr.split == "test").values
    y = tr.y
    sets = {"current inputs": feats,
            "+ project activity": feats + PROJ_ACTIVITY,
            "+ project activity and reviews": feats + PROJ_ACTIVITY + PROJ_REVIEWS,
            "+ client onboarding": feats + ONBOARDING,
            "+ all new inputs": feats + PROJ_ACTIVITY + PROJ_REVIEWS + ONBOARDING}
    results, models = {}, {}
    for name, cols in sets.items():
        m = lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.05, num_leaves=63, min_child_samples=100,
                               subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                               random_state=42, n_jobs=-1, verbose=-1)
        m.fit(X.loc[mtr, cols], y[mtr], eval_set=[(X.loc[mva, cols], y[mva])], eval_metric="average_precision",
              callbacks=[lgb.early_stopping(100, first_metric_only=True, verbose=False)])
        val = m.best_score_["valid_0"]["average_precision"]
        te = metrics(y[mte], m.predict_proba(X.loc[mte, cols])[
                     :, 1], tr.loc[mte, "days_since_last_activity"])
        results[name] = {"valid PR-AUC": val,
                         "trees": int(m.best_iteration_), **te}
        models[name] = (m, cols)
        print(
            f"done: {name:34s} valid PR-AUC {val:.4f} | test PR-AUC {te['PR-AUC']:.4f}", flush=True)

    base_val = results["current inputs"]["valid PR-AUC"]
    table = pd.DataFrame(results).T
    table["gain vs current (valid PR-AUC)"] = table["valid PR-AUC"] - base_val
    table["verdict"] = np.where(table.index == "current inputs", "reference",
                                np.where(table["gain vs current (valid PR-AUC)"] >= MIN_GAIN, "IMPROVES", "no meaningful gain"))
    pd.set_option("display.width", 250, "display.max_columns", 20)
    print("\n=== CANDIDATE INPUT SETS (validation decides; test shown for the record) ===")
    print(table.round(4).to_string())
    print(
        f"\n(Sanity check: the 'current inputs' validation PR-AUC should equal the earlier tuning run, 0.7264. Here: {base_val:.4f})")

    best = table[table.verdict == "IMPROVES"]
    if best.empty:
        print("\nDECISION: no new input set clears the bar - keep the current model.")
    else:
        pick = best["valid PR-AUC"].idxmax()
        m, cols = models[pick]
        imp = pd.Series(m.booster_.feature_importance("gain"), index=cols)
        imp = (100 * imp / imp.sum()).sort_values(ascending=False)
        print(
            f"\nDECISION: '{pick}' clears the bar. Share of model gain taken by the new inputs:")
        print(imp[[c for c in imp.index if c in new_cols]].round(
            2).head(10).to_string())

    model_dir.mkdir(exist_ok=True)
    json.dump({k: {a: round(float(b), 4) if not isinstance(b, str) else b for a, b in v.items()} for k, v in table.to_dict("index").items()},
              open(model_dir / "new_feature_test.json", "w"), indent=2)
    print("\nsaved: model/new_feature_test.json and",
          proc / "features_extra_30d.parquet")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--proc", default="data/processed")
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--model", default="model")
    a = ap.parse_args()
    main(a.proc, a.raw, a.model)
