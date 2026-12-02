"""
Code Klyro Master - Step 7a: score every active learner, explain each score, write the ranked at-risk list.

- Scores the learners still active on the data snapshot date (the is_scoring rows from Step 3a).
- Explanations use LightGBM's built-in exact SHAP values (pred_contrib=True) - no extra package needed.
  For each learner we show the top 3 factors that push their risk UP, in plain English.
- Tiers are set by risk RANK so the list size matches mentor capacity. Default: top 10% = Priority
  (about 22 learners per mentor per week across 100 mentors); next 10% = Watch. Adjustable, see options.
- No names or emails: only learner_id / enrollment_id (personal data was removed in Step 1).

Usage:
    python notebooks/07a_score_and_explain.py [--priority-pct 10] [--watch-pct 20]
"""
import argparse
import importlib.util
import json
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb

spec = importlib.util.spec_from_file_location("m04b", Path(__file__).with_name("04b_train_lightgbm.py"))
m04b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m04b)


def days(v):
    return f"{int(round(v))} day" + ("" if round(v) == 1 else "s")


def reason(feat, v):
    """Plain-English phrase for one feature value (v may be NaN = 'none yet')."""
    nan = pd.isna(v)
    if feat == "days_since_last_activity":
        return f"No learning activity for {days(v)}"
    if feat == "days_since_last_module_start":
        return "Has not started any module yet" if nan else f"Last started a module {days(v)} ago"
    if feat == "days_since_last_module_complete":
        return "No module completed yet" if nan else f"Last completed a module {days(v)} ago"
    if feat == "days_since_last_assessment":
        return "No assessment taken yet" if nan else f"Last assessment was {days(v)} ago"
    if feat == "days_since_last_session":
        return "No mentor session yet" if nan else f"No mentor session for {days(v)}"
    if feat == "avg_score":
        return "No assessment scores yet" if nan else f"Average assessment score is low ({v:.0f})" if v < 70 else f"Average assessment score {v:.0f}"
    if feat == "last_score":
        return "No assessment scores yet" if nan else f"Latest assessment score {v:.0f}"
    if feat == "min_score":
        return "No assessment scores yet" if nan else f"Lowest assessment score {v:.0f}"
    if feat == "n_failed":
        return f"{int(v)} failed assessment(s)"
    if feat == "logins_14d":
        return f"Only {int(v)} login(s) in the last 14 days"
    if feat in ("events_7d", "events_14d", "events_30d"):
        return f"Only {int(v)} learning events in the last {feat.split('_')[1][:-1]} days"
    if feat in ("active_days_7d", "active_days_14d", "active_days_30d"):
        return f"Active on {int(v)} day(s) in the last {feat.split('_')[2][:-1]} days"
    if feat == "events_trend_7d":
        return f"Weekly activity change: {v:+.0f} events vs the week before"
    if feat == "goal_attainment_7d":
        return f"Studied {v:.0%} of weekly hours goal last week"
    if feat == "modules_per_week":
        return f"Slow pace: {v:.2f} modules per week"
    if feat == "modules_started":
        return f"Only {int(v)} module(s) started"
    if feat == "modules_completed":
        return f"Only {int(v)} module(s) completed"
    if feat == "pct_pathway_completed":
        return f"{v:.0%} of pathway completed"
    if feat == "days_since_last_project":
        return "No project submitted yet" if nan else f"Last submitted a project {days(v)} ago"
    if feat == "proj_submissions":
        return f"Only {int(v)} project submission(s)"
    if feat == "proj_resubmissions":
        return f"{int(v)} project resubmission(s)"
    if feat == "days_enrolled":
        return f"Enrolled {days(v)} ago"
    if feat == "weekly_hours_goal":
        return f"Weekly hours goal is {v:g}h"
    if feat == "n_sessions":
        return f"Only {int(v)} mentor session(s) so far"
    if feat == "sessions_30d":
        return f"{int(v)} mentor session(s) in the last 30 days"
    if feat == "exercises_14d":
        return f"{int(v)} exercise(s) in the last 14 days"
    if feat == "minutes_on_completed":
        return f"{v:.0f} minutes spent on completed modules"
    return f"{feat.replace('_', ' ')}: {v if nan else (round(v, 2) if isinstance(v, (float, np.floating)) else v)}"


def action(row):
    """Simple, transparent rules for a suggested next step. To be confirmed with mentors / Business Analyst."""
    d = row.days_since_last_activity
    if row.no_activity_yet:
        return "Send a welcome nudge and offer a short onboarding call"
    if d >= 14:
        return "Urgent: call or message this week - learner is close to dropping out"
    if d >= 8:
        return "Personal check-in message this week; ask what is blocking progress"
    if pd.notna(row.last_score) and row.last_score < 60:
        return "Offer help on the last assessment topic and a revision plan"
    if pd.isna(row.days_since_last_session) or row.days_since_last_session > 30:
        return "Book a mentor session"
    return "Encourage with a quick note; keep on the watch-list"


def main(proc, horizon, priority_pct, watch_pct):
    proc = Path(proc)
    f = pd.read_parquet(proc / f"features_{horizon}d.parquet")
    sc = f[f.is_scoring].copy().reset_index(drop=True)
    meta = json.load(open("model/lgbm_30d_meta.json"))
    cats, feats = meta["categories"], meta["features"]
    booster = lgb.Booster(model_file="model/lgbm_30d_final.txt")

    X, _ = m04b.prepare(sc.drop(columns=[c for c in ["y", "split"] if c in sc.columns]), cats)
    X = X[feats]
    sc["risk_score"] = booster.predict(X)
    contrib = booster.predict(X, pred_contrib=True)          # last column = baseline
    shap_vals = contrib[:, :-1]

    # Check that the explanations are exact: sigmoid(sum of contributions) must equal the score
    recon = 1 / (1 + np.exp(-contrib.sum(axis=1)))
    print("explanation check - max |score - rebuilt score|:", float(np.abs(recon - sc.risk_score).max()))

    # Top 3 factors pushing risk UP, as plain English
    order = np.argsort(-shap_vals, axis=1)[:, :3]
    r = {1: [], 2: [], 3: []}
    for i in range(len(sc)):
        for j in range(3):
            k = order[i, j]
            ok = shap_vals[i, k] > 0
            r[j + 1].append(reason(feats[k], X.iloc[i, k] if not hasattr(X.iloc[i, k], "categories") else X.iloc[i, k]) if ok else "")
    for j in (1, 2, 3):
        sc[f"reason_{j}"] = r[j]

    # Rank, tiers, action
    sc = sc.sort_values("risk_score", ascending=False).reset_index(drop=True)
    sc["rank"] = np.arange(1, len(sc) + 1)
    n = len(sc)
    sc["tier"] = np.where(sc["rank"] <= n * priority_pct / 100, "Priority",
                  np.where(sc["rank"] <= n * watch_pct / 100, "Watch", "Standard"))
    sc["suggested_action"] = sc.apply(action, axis=1)

    # Last mentor seen (so lists can be routed to mentors)
    ses = pd.read_parquet(proc / "sessions.parquet").sort_values("session_date")
    last_m = ses.groupby("learner_id").mentor_id.last().rename("last_mentor_id")
    sc = sc.merge(last_m, on="learner_id", how="left")
    sc = sc.sort_values("rank")

    pw = pd.read_parquet(proc / "pathways.parquet")[["pathway_id", "pathway_name"]]
    sc = sc.merge(pw, on="pathway_id", how="left").sort_values("rank")

    cols = ["rank", "enrollment_id", "learner_id", "pathway_name", "risk_score", "tier",
            "days_since_last_activity", "reason_1", "reason_2", "reason_3", "suggested_action", "last_mentor_id"]
    out = sc[cols].copy()
    out["risk_score"] = out.risk_score.round(3)
    out.to_csv(proc / "at_risk_ranked.csv", index=False)
    out.to_parquet(proc / "at_risk_ranked.parquet", index=False)

    imp = pd.Series(np.abs(shap_vals).mean(axis=0), index=feats).sort_values(ascending=False)
    Path("model").mkdir(exist_ok=True)
    imp.round(4).to_csv("model/shap_global_importance.csv", header=["mean_abs_shap"])

    print(f"\nscored learners: {n}")
    print("tier counts:", out.tier.value_counts().to_dict())
    print("mean risk score:", round(out.risk_score.mean(), 3), "| median:", round(out.risk_score.median(), 3))
    print("\nrisk score by tier (min / mean / max):")
    print(out.groupby("tier").risk_score.agg(["min", "mean", "max"]).round(3).to_string())
    print("\nPriority list by pathway:\n", out[out.tier == "Priority"].pathway_name.value_counts().to_string())
    print("\nTop 10 global drivers (mean |SHAP|):\n", imp.head(10).round(3).to_string())
    pd.set_option("display.width", 250, "display.max_colwidth", 60)
    print("\nFirst 5 rows of the list:")
    print(out.head(5)[["rank", "learner_id", "risk_score", "tier", "reason_1", "reason_2", "suggested_action"]].to_string(index=False))
    print("\nA 'Watch' example:")
    print(out[out.tier == "Watch"].head(3)[["rank", "learner_id", "risk_score", "reason_1", "reason_2", "reason_3"]].to_string(index=False))
    print("\nsaved:", proc / "at_risk_ranked.csv", "(and .parquet), model/shap_global_importance.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--proc", default="data/processed")
    ap.add_argument("--horizon", type=int, default=30)
    ap.add_argument("--priority-pct", type=float, default=10, help="top X%% of risk ranks = Priority tier")
    ap.add_argument("--watch-pct", type=float, default=20, help="top X%% of risk ranks = Watch tier or higher")
    a = ap.parse_args()
    main(a.proc, a.horizon, a.priority_pct, a.watch_pct)
