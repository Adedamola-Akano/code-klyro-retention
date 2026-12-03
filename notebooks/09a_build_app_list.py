"""
Code Klyro Master - Step 9a: build the app-ready at-risk list (the file the Streamlit app and Power BI will read).

Improvements over the Step 7a list:
  1. DISTINCT reasons. Related features are grouped into five areas
       Recent activity | Progress | Assessments | Mentor contact | Profile and history
     and each learner's top 3 reasons come from 3 DIFFERENT areas (no more "average score 28" + "latest score 28").
  2. Only meaningful reasons are shown (e.g. "last assessment 7 days ago" is not a warning sign, so it is hidden).
  3. Confidence labels from Step 7b are merged in, so mentors know which flags are solid.

Inputs : data/processed/at_risk_ranked.parquet (7a), data/processed/at_risk_compare.csv (7b), model files
Output : data/processed/at_risk_app_list.csv and .parquet   (learner IDs only - no names or emails)

Usage:
    python notebooks/09a_build_app_list.py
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


m04b = load_mod("m04b", "04b_train_lightgbm.py")
m07a = load_mod("m07a", "07a_score_and_explain.py")

RECENT = {"days_since_last_activity", "events_7d", "events_14d", "events_30d", "events_prev7d", "events_trend_7d",
          "minutes_7d", "minutes_14d", "minutes_30d", "minutes_prev7d", "minutes_trend_7d", "active_days_7d",
          "active_days_14d", "active_days_30d", "logins_14d", "exercises_14d", "forum_14d", "no_activity_yet",
          "goal_attainment_7d"}
PROGRESS = {"days_since_last_project", "proj_submissions", "proj_resubmissions", "days_since_last_module_start", "days_since_last_module_complete", "modules_started",
            "modules_completed", "pct_pathway_completed", "modules_per_week", "minutes_on_completed",
            "avg_attempts_completed"}
ASSESS = {"n_assessments", "avg_score", "min_score", "last_score", "n_failed", "days_since_last_assessment"}
MENTOR = {"n_sessions", "avg_rating", "sessions_30d", "days_since_last_session"}
MIN_FAMILY_PUSH = 0.10      # a group must push risk up by at least this much (net, log-odds) to be shown


def family(feat):
    if feat in RECENT:
        return "Recent activity"
    if feat in PROGRESS:
        return "Progress"
    if feat in ASSESS:
        return "Assessments"
    if feat in MENTOR:
        return "Mentor contact"
    return "Profile and history"


def phrase(feat, v):
    """Reason text, or None when the value is not a meaningful warning sign."""
    nan = pd.isna(v)
    if feat in ("proj_submissions", "proj_resubmissions"):
        return None
    if feat == "days_since_last_project":
        return None if (nan or v < 14) else f"Last submitted a project {m07a.days(v)} ago"
    if feat in ("days_since_last_module_start", "days_since_last_module_complete",
                "days_since_last_assessment", "days_since_last_session"):
        if not nan and v < 10:
            return None
    if feat in ("avg_score", "last_score", "min_score") and not nan and v >= 70:
        return None
    if feat == "events_trend_7d" and (nan or v >= 0):
        return None
    if feat == "n_failed" and (nan or v < 1):
        return None
    if feat == "weekly_hours_goal":
        return f"Weekly hours goal is only {v:g}h" if v <= 3 else None
    if feat == "events_total":
        return f"Low overall engagement: {int(v)} learning events in total"
    if feat == "active_days_total":
        return f"Active on only {int(v)} day(s) overall"
    if feat in ("days_enrolled", "avg_rating", "avg_attempts_completed", "minutes_on_completed") or feat in m04b.CAT_COLS \
            or feat in m04b.BOOL_COLS and feat != "no_activity_yet":
        return None
    if feat == "no_activity_yet":
        return "Has not started learning yet" if v else None
    if feat.startswith("events_prev") or feat.startswith("minutes_prev") or feat == "minutes_trend_7d":
        return None
    return m07a.reason(feat, v)


def main(proc, horizon):
    proc = Path(proc)
    f = pd.read_parquet(proc / f"features_{horizon}d.parquet")
    sc = f[f.is_scoring].copy().reset_index(drop=True)
    ranked = pd.read_parquet(proc / "at_risk_ranked.parquet")
    cmp_ = pd.read_csv(proc / "at_risk_compare.csv")[["enrollment_id", "confidence", "score_oct25", "tier_oct25"]]
    meta = json.load(open("model/lgbm_30d_meta.json"))
    cats, feats = meta["categories"], meta["features"]
    booster = lgb.Booster(model_file="model/lgbm_30d_final.txt")

    X, _ = m04b.prepare(sc.drop(columns=[c for c in ["y", "split"] if c in sc.columns]), cats)
    X = X[feats]
    contrib = booster.predict(X, pred_contrib=True)[:, :-1]
    fam_of = np.array([family(c) for c in feats])
    fams = ["Recent activity", "Progress", "Assessments", "Mentor contact", "Profile and history"]
    fam_idx = {fm: np.where(fam_of == fm)[0] for fm in fams}
    vals = X.reset_index(drop=True)

    reasons, areas = [], []
    for i in range(len(sc)):
        fam_push = {fm: contrib[i, idx].sum() for fm, idx in fam_idx.items()}   # SHAP is additive: group sum is exact
        chosen = []
        for fm in sorted(fam_push, key=fam_push.get, reverse=True):
            if fam_push[fm] < MIN_FAMILY_PUSH:
                break
            idx = fam_idx[fm]
            for k in idx[np.argsort(-contrib[i, idx])]:
                if contrib[i, k] <= 0:
                    break
                v = vals.iloc[i, k]
                txt = phrase(feats[k], v)
                if txt:
                    chosen.append((txt, fm))
                    break
            if len(chosen) == 3:
                break
        reasons.append([c[0] for c in chosen] + [""] * (3 - len(chosen)))
        areas.append([c[1] for c in chosen] + [""] * (3 - len(chosen)))
    R = pd.DataFrame(reasons, columns=["reason_1", "reason_2", "reason_3"])
    A = pd.DataFrame(areas, columns=["area_1", "area_2", "area_3"])
    new = pd.concat([sc[["enrollment_id"]], R, A], axis=1)

    keep = ["rank", "enrollment_id", "learner_id", "pathway_name", "risk_score", "tier",
            "days_since_last_activity", "suggested_action", "last_mentor_id"]
    out = ranked[keep].merge(new, on="enrollment_id", how="left").merge(cmp_, on="enrollment_id", how="left")
    out["confidence"] = out.confidence.fillna("Not flagged on 1 Nov")

    # Descriptive fields shown beside the learner ID (no learner names or emails)
    n_rows = len(out)
    L = pd.read_parquet(proc / "learners.parquet")[["learner_id", "org_id", "cohort_id", "country", "learner_type", "signup_date"]]
    O = pd.read_parquet(proc / "organizations.parquet")[["org_id", "org_name"]].rename(columns={"org_name": "organisation"})
    C = pd.read_parquet(proc / "cohorts.parquet")[["cohort_id", "cohort_name"]].rename(columns={"cohort_name": "cohort"})
    M = pd.read_parquet(proc / "mentors.parquet")[["mentor_id", "mentor_name"]]
    M["last_mentor"] = M.mentor_name + " (mentor " + M.mentor_id.astype(str) + ")"   # names repeat, so the number is kept
    out = (out.merge(L, on="learner_id", how="left").merge(O, on="org_id", how="left")
              .merge(C, on="cohort_id", how="left")
              .merge(M[["mentor_id", "last_mentor"]], left_on="last_mentor_id", right_on="mentor_id", how="left"))
    assert len(out) == n_rows, "a lookup duplicated or lost rows"
    out = out.rename(columns={"tier": "risk_tier", "area_1": "main_driver_area"})
    out["score_oct25"] = out.score_oct25.round(3)
    cols = ["rank", "enrollment_id", "learner_id", "pathway_name", "organisation", "cohort", "country",
            "learner_type", "signup_date", "risk_score", "risk_tier", "confidence",
            "days_since_last_activity", "main_driver_area", "reason_1", "reason_2", "reason_3",
            "suggested_action", "last_mentor_id", "last_mentor", "score_oct25", "tier_oct25"]
    out = out[cols].sort_values("rank")
    out.to_csv(proc / "at_risk_app_list.csv", index=False)
    out.to_parquet(proc / "at_risk_app_list.parquet", index=False)

    n_r = (out[["reason_1", "reason_2", "reason_3"]] != "").sum(axis=1)
    pri = out[out.risk_tier == "Priority"]
    pd.set_option("display.width", 250, "display.max_colwidth", 70)
    print("rows:", len(out), "| Priority:", len(pri))
    print(f"descriptive fields filled: organisation {out.organisation.notna().mean():.1%} | cohort {out.cohort.notna().mean():.1%} | "
          f"country {out.country.notna().mean():.1%} | learner type {out.learner_type.notna().mean():.1%} | "
          f"signup date {out.signup_date.notna().mean():.1%} | last mentor {out.last_mentor.notna().mean():.1%}")
    print("\nnumber of reasons shown (Priority learners):\n", n_r[pri.index].value_counts().sort_index().to_string())
    print("\nmain driver area (Priority learners):\n", pri.main_driver_area.value_counts().to_string())
    shown = A.values
    dup = sum(len({a for a in r if a}) < sum(1 for a in r if a) for r in shown)
    print("\nlearners with a repeated area among their reasons (must be 0):", dup)
    print("\nconfidence x risk tier:\n", pd.crosstab(out.confidence, out.risk_tier)
          .reindex(columns=["Priority", "Watch", "Standard"]).to_string())
    print("\nTop 5 Priority learners:")
    print(pri.head(5)[["rank", "learner_id", "risk_score", "confidence", "reason_1", "reason_2", "reason_3"]].to_string(index=False))
    print("\n3 Priority learners from the middle of the list:")
    mid = pri.iloc[1000:1003]
    print(mid[["rank", "learner_id", "risk_score", "confidence", "reason_1", "reason_2", "reason_3"]].to_string(index=False))
    print("\nsaved:", proc / "at_risk_app_list.csv", "(and .parquet)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--proc", default="data/processed")
    ap.add_argument("--horizon", type=int, default=30)
    a = ap.parse_args()
    main(a.proc, a.horizon)
