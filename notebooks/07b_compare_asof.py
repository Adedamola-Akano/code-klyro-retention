"""
Code Klyro Master - Step 7b: is the 1 Nov at-risk list robust to the thin final week of data?

We score the SAME learners (those active on 1 Nov) at earlier "as-of" dates (4, 11, 18, 25 Oct), using
only data dated before each as-of date, then compare with the 1 Nov scores.

  - If scores jump only on the last date, the thin final week is inflating risk.
  - If the same learners are at the top on 25 Oct and 1 Nov, the ranking is robust either way.

Reuses the feature functions from 03b_build_features.py and prepare() from 04b_train_lightgbm.py.
A built-in check rebuilds the 1 Nov features and confirms they match Step 3b exactly.

Output: data/processed/at_risk_compare.csv  (rank/score on both dates + a confidence label)

Usage:
    python notebooks/07b_compare_asof.py [--priority-pct 10] [--watch-pct 20]
"""
import argparse
import importlib.util
import json
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb


def load_mod(name, filename):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


m03b = load_mod("m03b", "03b_build_features.py")
m04b = load_mod("m04b", "04b_train_lightgbm.py")
D = pd.Timedelta


def rebuild(ctx, rows, S):
    """Same recipe as Step 3b, for one as-of date S, using only records dated before S."""
    r = rows.copy()
    r["snapshot_date"] = S
    r["days_enrolled"] = (S - r.enrolled_date).dt.days
    r["is_scoring"] = True
    r["dropout_30d"] = pd.NA
    r = r.merge(m03b.activity_features(ctx["daily"], S), on=["learner_id", "pathway_id"], how="left")
    r = r.merge(m03b.progress_features(ctx["prog"], S), on="enrollment_id", how="left")
    r = r.merge(m03b.assessment_features(ctx["asm"], S), on=["learner_id", "pathway_id"], how="left")
    r = r.merge(m03b.session_features(ctx["ses"], S), on="learner_id", how="left")
    r = r.merge(m03b.project_features(ctx["proj"], S), on=["learner_id", "pathway_id"], how="left")
    r["days_since_last_activity"] = (S - r.last_day).dt.days
    r["no_activity_yet"] = r.last_day.isna()
    r["days_since_last_module_start"] = (S - r.last_start).dt.days
    r["days_since_last_module_complete"] = (S - r.last_complete).dt.days
    r["days_since_last_assessment"] = (S - r.last_assessed).dt.days
    r["days_since_last_session"] = (S - r.last_session).dt.days
    f = r.drop(columns=["last_day", "last_start", "last_complete", "last_assessed", "last_session"])

    f["days_since_last_activity"] = f.days_since_last_activity.fillna(f.days_enrolled)
    zero_cols = [c for c in f.columns if c.startswith(("events_", "minutes_", "active_days_", "logins_",
                 "exercises_", "forum_", "modules_started", "modules_completed", "n_assessments",
                 "n_failed", "n_sessions", "sessions_30d", "minutes_on_completed",
                 "proj_submissions", "proj_resubmissions"))]
    f[zero_cols] = f[zero_cols].fillna(0)
    f["events_trend_7d"] = f.events_7d - f.events_prev7d
    f["minutes_trend_7d"] = f.minutes_7d - f.minutes_prev7d
    f["pct_pathway_completed"] = f.modules_completed / f.merge(
        ctx["base"][["enrollment_id", "n_modules_in_pathway"]], on="enrollment_id", how="left").n_modules_in_pathway.values
    f["modules_per_week"] = f.modules_completed / np.maximum(f.days_enrolled / 7, 1)
    f = f.merge(ctx["static"], on="enrollment_id", how="left")
    f["goal_attainment_7d"] = f.minutes_7d / (f.weekly_hours_goal * 60)
    return f


def tiers(score, priority_pct=10, watch_pct=20):
    rank = score.rank(method="first", ascending=False)
    n = len(score)
    return rank, np.where(rank <= n * priority_pct / 100, "Priority",
                          np.where(rank <= n * watch_pct / 100, "Watch", "Standard"))


def main(proc, horizon, priority_pct, watch_pct):
    proc = Path(proc)
    base = pd.read_parquet(proc / "enrollment_base.parquet")
    snap = pd.read_parquet(proc / f"snapshots_{horizon}d.parquet")
    stored = pd.read_parquet(proc / f"features_{horizon}d.parquet")
    stored = stored[stored.is_scoring].set_index("enrollment_id").sort_index()
    nov1 = pd.Timestamp("2026-11-01")

    mods = pd.read_parquet(proc / "modules.parquet")
    asm = pd.read_parquet(proc / "assessments.parquet").merge(mods[["module_id", "pathway_id"]], on="module_id")
    asm = asm.sort_values("assessed_at")
    asm["failed"] = (~asm.passed).astype(int)
    ctx = {
        "daily": m03b.build_daily(pd.read_parquet(proc / "activity.parquet")),
        "prog": pd.read_parquet(proc / "progress.parquet"),
        "asm": asm,
        "ses": pd.read_parquet(proc / "sessions.parquet").sort_values("session_date"),
        "proj": pd.read_parquet(proc / "projects.parquet"),
        "base": base,
        "static": base[["enrollment_id", "learner_type", "acquisition_channel", "prior_experience", "country",
                        "weekly_hours_goal", "weekly_hours_goal_missing", "has_mentor", "is_org_learner",
                        "mentor_ratio", "multi_pathway_learner", "org_industry"]],
    }
    rows_all = snap[snap.is_scoring][["enrollment_id", "learner_id", "pathway_id", "enrolled_date"]]

    meta = json.load(open("model/lgbm_30d_meta.json"))
    cats, feats = meta["categories"], meta["features"]
    booster = lgb.Booster(model_file="model/lgbm_30d_final.txt")

    def score(f):
        X, _ = m04b.prepare(f.drop(columns=[c for c in ["y", "split"] if c in f.columns]), cats)
        return pd.Series(booster.predict(X[feats]), index=f.enrollment_id.values)

    # ---- Built-in check: the rebuild at 1 Nov must equal the Step 3b features ----
    f_nov = rebuild(ctx, rows_all, nov1).set_index("enrollment_id").sort_index()
    common = [c for c in feats if c in stored.columns and pd.api.types.is_numeric_dtype(stored[c])]
    a = f_nov[common].astype(float).values
    b = stored.loc[f_nov.index, common].astype(float).values
    ok = np.allclose(a, b, equal_nan=True)
    print(f"feature rebuild check at 1 Nov vs Step 3b ({len(common)} numeric features): "
          f"{'IDENTICAL' if ok else 'MISMATCH - stop and tell Claude'}")
    s_nov = score(f_nov.reset_index())

    # ---- Score the same learners at earlier as-of dates ----
    dates = [pd.Timestamp(d) for d in ["2026-10-04", "2026-10-11", "2026-10-18", "2026-10-25"]]
    scores = {nov1: s_nov}
    silent3 = {nov1: (f_nov.days_since_last_activity <= 3).mean()}
    for S in dates:
        rows = rows_all[rows_all.enrolled_date <= S]
        f = rebuild(ctx, rows, S)
        scores[S] = score(f)
        silent3[S] = (f.days_since_last_activity <= 3).mean()

    # ---- Trend table on the SAME set of learners (enrolled by 4 Oct, active on 1 Nov) ----
    common_ids = scores[dates[0]].index
    print(f"\nlearners scored at every date (enrolled by 4 Oct, active on 1 Nov): {len(common_ids)}")
    top_nov = tiers(s_nov.loc[common_ids], priority_pct, watch_pct)[0] <= len(common_ids) * priority_pct / 100
    top_nov = set(s_nov.loc[common_ids].index[top_nov.values])
    rows = []
    for S in dates + [nov1]:
        s = scores[S].loc[common_ids]
        rk, tr = tiers(s, priority_pct, watch_pct)
        top5 = set(s.index[(rk <= len(s) * priority_pct / 100).values])
        rows.append({"as-of date": S.date(), "mean risk score": round(s.mean(), 3),
                     "share active in last 3 days": round(silent3[S], 3),
                     f"overlap of top {priority_pct:g}% with 1 Nov top {priority_pct:g}%": round(len(top5 & top_nov) / len(top5), 3)})
    print("\n=== RISK OVER TIME FOR THE SAME LEARNERS ===")
    print(pd.DataFrame(rows).to_string(index=False))

    # ---- Compare 25 Oct and 1 Nov lists ----
    o25 = pd.Timestamp("2026-10-25")
    ids = scores[o25].index.intersection(s_nov.index)
    cmp_ = pd.DataFrame({"score_oct25": scores[o25].loc[ids], "score_nov1": s_nov.loc[ids]})
    cmp_["rank_oct25"], cmp_["tier_oct25"] = tiers(cmp_.score_oct25, priority_pct, watch_pct)
    cmp_["rank_nov1"], cmp_["tier_nov1"] = tiers(cmp_.score_nov1, priority_pct, watch_pct)
    cmp_["rank_oct25"] = cmp_.rank_oct25.astype(int)
    cmp_["rank_nov1"] = cmp_.rank_nov1.astype(int)
    print(f"\n=== 25 OCT vs 1 NOV (same {len(cmp_)} learners) ===")
    print("rank correlation (Spearman):", round(cmp_.score_oct25.corr(cmp_.score_nov1, method="spearman"), 3))
    print("mean score  25 Oct:", round(cmp_.score_oct25.mean(), 3), "| 1 Nov:", round(cmp_.score_nov1.mean(), 3))
    print("tier movement (rows = 25 Oct tier, columns = 1 Nov tier):")
    print(pd.crosstab(cmp_.tier_oct25, cmp_.tier_nov1).reindex(index=["Priority", "Watch", "Standard"],
                                                               columns=["Priority", "Watch", "Standard"]).to_string())

    def label(r):
        if r.tier_nov1 == "Priority" and r.tier_oct25 == "Priority":
            return "Confirmed: Priority on both dates"
        if r.tier_nov1 in ("Priority", "Watch") and r.tier_oct25 in ("Priority", "Watch"):
            return "Likely: high risk on both dates"
        if r.tier_nov1 in ("Priority", "Watch"):
            return "Check first: risk rose only in the last week"
        return "Not flagged on 1 Nov"
    cmp_["confidence"] = cmp_.apply(label, axis=1)
    print("\nconfidence labels:\n", cmp_.confidence.value_counts().to_string())

    out = cmp_.reset_index(names="enrollment_id").merge(
        base[["enrollment_id", "learner_id"]], on="enrollment_id", how="left").sort_values("rank_nov1")
    out[["score_oct25", "score_nov1"]] = out[["score_oct25", "score_nov1"]].round(3)
    out = out[["rank_nov1", "enrollment_id", "learner_id", "score_nov1", "tier_nov1",
               "rank_oct25", "score_oct25", "tier_oct25", "confidence"]]
    out.to_csv(proc / "at_risk_compare.csv", index=False)
    print("\nsaved:", proc / "at_risk_compare.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--proc", default="data/processed")
    ap.add_argument("--horizon", type=int, default=30)
    ap.add_argument("--priority-pct", type=float, default=10, help="top X%% of risk ranks = Priority tier")
    ap.add_argument("--watch-pct", type=float, default=20, help="top X%% of risk ranks = Watch tier or higher")
    x = ap.parse_args()
    main(x.proc, x.horizon, x.priority_pct, x.watch_pct)
