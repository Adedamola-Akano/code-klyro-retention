"""
Code Klyro Master - Step 3b: add point-in-time features to the weekly snapshots.

LEAK RULE: for a snapshot dated S, every feature uses only records dated BEFORE S
(activity day < S, progress/assessment/session timestamp < S). Nothing from S onwards.

Input : data/processed/snapshots_30d.parquet  (from Step 3a) + the cleaned tables from Step 1/2
Output: data/processed/features_30d.parquet

Usage:
    python notebooks/03b_build_features.py [--horizon 30]
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

D = pd.Timedelta


def build_daily(activity):
    a = activity[["learner_id", "pathway_id", "ts", "activity_type", "duration_minutes"]].copy()
    a["day"] = a.ts.dt.normalize()
    for t, col in [("login", "logins"), ("exercise", "exercises"), ("forum", "forum_posts")]:
        a[col] = (a.activity_type == t).astype(int)
    return (a.groupby(["learner_id", "pathway_id", "day"])
            .agg(events=("ts", "size"), minutes=("duration_minutes", "sum"),
                 logins=("logins", "sum"), exercises=("exercises", "sum"),
                 forum_posts=("forum_posts", "sum"))
            .reset_index())


def activity_features(daily, S):
    k = ["learner_id", "pathway_id"]
    d = daily[daily.day < S]
    out = (d.groupby(k).agg(last_day=("day", "max"), events_total=("events", "sum"),
                            active_days_total=("day", "nunique")).reset_index())
    for w in (7, 14, 30):
        dw = d[d.day >= S - D(days=w)]
        a = dw.groupby(k).agg(**{f"events_{w}d": ("events", "sum"),
                                 f"minutes_{w}d": ("minutes", "sum"),
                                 f"active_days_{w}d": ("day", "nunique")}).reset_index()
        out = out.merge(a, on=k, how="left")
    d14 = d[d.day >= S - D(days=14)]
    a = d14.groupby(k).agg(logins_14d=("logins", "sum"), exercises_14d=("exercises", "sum"),
                           forum_14d=("forum_posts", "sum")).reset_index()
    out = out.merge(a, on=k, how="left")
    prev = d[(d.day >= S - D(days=14)) & (d.day < S - D(days=7))]
    a = prev.groupby(k).agg(events_prev7d=("events", "sum"), minutes_prev7d=("minutes", "sum")).reset_index()
    return out.merge(a, on=k, how="left")


def progress_features(pr, S):
    st = (pr[pr.started_at < S].groupby("enrollment_id")
          .agg(modules_started=("module_id", "nunique"), last_start=("started_at", "max")).reset_index())
    cp = (pr[pr.completed_at.notna() & (pr.completed_at < S)].groupby("enrollment_id")
          .agg(modules_completed=("module_id", "nunique"), last_complete=("completed_at", "max"),
               minutes_on_completed=("time_spent_minutes", "sum"),
               avg_attempts_completed=("attempts", "mean")).reset_index())
    return st.merge(cp, on="enrollment_id", how="outer")


def assessment_features(asm, S):
    a = asm[asm.assessed_at < S]
    return (a.groupby(["learner_id", "pathway_id"])
            .agg(n_assessments=("score", "size"), avg_score=("score", "mean"),
                 min_score=("score", "min"), last_score=("score", "last"),
                 n_failed=("failed", "sum"), last_assessed=("assessed_at", "max")).reset_index())


def session_features(ses, S):
    s = ses[ses.session_date < S]
    g = s.groupby("learner_id").agg(n_sessions=("session_id", "size"), last_session=("session_date", "max"),
                                    avg_rating=("learner_rating", "mean")).reset_index()
    s30 = s[s.session_date >= S - D(days=30)].groupby("learner_id").size().rename("sessions_30d").reset_index()
    return g.merge(s30, on="learner_id", how="left")


def project_features(P, S):
    """Project-submission inputs (added in v1.1). Uses only submissions dated BEFORE the snapshot date S."""
    d = P[P.ts < S]
    out = (d.groupby(["learner_id", "pathway_id"])
           .agg(proj_submissions=("project_id", "size"), n_mod=("module_id", "nunique"), last_ts=("ts", "max"))
           .reset_index())
    out["proj_resubmissions"] = out.proj_submissions - out.n_mod      # submissions beyond the first per module
    out["days_since_last_project"] = (S - out.last_ts).dt.days
    return out[["learner_id", "pathway_id", "proj_submissions", "proj_resubmissions", "days_since_last_project"]]


def main(proc, horizon):
    proc = Path(proc)
    snap = pd.read_parquet(proc / f"snapshots_{horizon}d.parquet")
    base = pd.read_parquet(proc / "enrollment_base.parquet")
    daily = build_daily(pd.read_parquet(proc / "activity.parquet"))
    prog = pd.read_parquet(proc / "progress.parquet")
    mods = pd.read_parquet(proc / "modules.parquet")
    asm = pd.read_parquet(proc / "assessments.parquet").merge(mods[["module_id", "pathway_id"]], on="module_id")
    asm = asm.sort_values("assessed_at")
    asm["failed"] = (~asm.passed).astype(int)
    ses = pd.read_parquet(proc / "sessions.parquet").sort_values("session_date")
    proj = pd.read_parquet(proc / "projects.parquet")      # made by 01b_ingest_projects.py

    parts = []
    for S, rows in snap.groupby("snapshot_date"):
        r = rows.merge(activity_features(daily, S), on=["learner_id", "pathway_id"], how="left")
        r = r.merge(progress_features(prog, S), on="enrollment_id", how="left")
        r = r.merge(assessment_features(asm, S), on=["learner_id", "pathway_id"], how="left")
        r = r.merge(session_features(ses, S), on="learner_id", how="left")
        r = r.merge(project_features(proj, S), on=["learner_id", "pathway_id"], how="left")
        # recency features (days before snapshot)
        r["days_since_last_activity"] = (S - r.last_day).dt.days
        r["no_activity_yet"] = r.last_day.isna()
        r["days_since_last_module_start"] = (S - r.last_start).dt.days
        r["days_since_last_module_complete"] = (S - r.last_complete).dt.days
        r["days_since_last_assessment"] = (S - r.last_assessed).dt.days
        r["days_since_last_session"] = (S - r.last_session).dt.days
        parts.append(r.drop(columns=["last_day", "last_start", "last_complete", "last_assessed", "last_session"]))
        print("built", S.date(), len(r))
    f = pd.concat(parts, ignore_index=True)

    # No activity yet -> recency = time since enrolment (they have been silent since day 0)
    f["days_since_last_activity"] = f.days_since_last_activity.fillna(f.days_enrolled)

    # Counts: missing means "none yet" -> 0
    zero_cols = [c for c in f.columns if c.startswith(("events_", "minutes_", "active_days_", "logins_",
                 "exercises_", "forum_", "modules_started", "modules_completed", "n_assessments",
                 "n_failed", "n_sessions", "sessions_30d", "minutes_on_completed",
                 "proj_submissions", "proj_resubmissions"))]
    f[zero_cols] = f[zero_cols].fillna(0)

    # Trends and ratios
    f["events_trend_7d"] = f.events_7d - f.events_prev7d
    f["minutes_trend_7d"] = f.minutes_7d - f.minutes_prev7d
    f["pct_pathway_completed"] = f.modules_completed / f.merge(
        base[["enrollment_id", "n_modules_in_pathway"]], on="enrollment_id", how="left").n_modules_in_pathway.values
    f["modules_per_week"] = f.modules_completed / np.maximum(f.days_enrolled / 7, 1)

    # Static learner / pathway / org context
    static = base[["enrollment_id", "learner_type", "acquisition_channel", "prior_experience", "country",
                   "weekly_hours_goal", "weekly_hours_goal_missing", "has_mentor", "is_org_learner",
                   "mentor_ratio", "multi_pathway_learner", "org_industry"]]
    f = f.merge(static, on="enrollment_id", how="left")
    f["goal_attainment_7d"] = f.minutes_7d / (f.weekly_hours_goal * 60)

    f.to_parquet(proc / f"features_{horizon}d.parquet", index=False)

    tr = f[~f.is_scoring].copy()
    tr["y"] = tr.dropout_30d.astype(int)
    print("\nshape:", f.shape, "| training rows:", len(tr), "| scoring rows:", int(f.is_scoring.sum()))
    print("no activity yet (training rows):", round(tr.no_activity_yet.mean(), 3))
    tr["recency"] = pd.cut(tr.days_since_last_activity, [-1, 3, 7, 14, 21, 10_000])
    print("\nSANITY CHECK - dropout rate by days since last activity (should rise):")
    print(tr.groupby("recency", observed=True).y.agg(rows="size", rate=lambda x: round(x.mean(), 3)).to_string())
    tr["trend"] = pd.cut(tr.events_trend_7d, [-1e9, -10, -1, 0, 10, 1e9])
    print("\nSANITY CHECK - dropout rate by weekly activity trend (falling activity should be riskier):")
    print(tr.groupby("trend", observed=True).y.agg(rows="size", rate=lambda x: round(x.mean(), 3)).to_string())
    print("\nsaved:", proc / f"features_{horizon}d.parquet")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--proc", default="data/processed")
    ap.add_argument("--horizon", type=int, default=30)
    a = ap.parse_args()
    main(a.proc, a.horizon)
