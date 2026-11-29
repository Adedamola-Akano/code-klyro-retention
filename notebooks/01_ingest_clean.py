"""
Code Klyro Master - Step 1: ingest + clean raw JSON -> Parquet.

Usage:
    python 01_ingest_clean.py --raw path/to/json_folder --out data/clean

Outputs (Parquet) + dq_report.json. Row counts are logged so every cleaning
decision is auditable. Nothing is silently dropped except exact duplicates.
"""
import argparse
import json
from pathlib import Path
import pandas as pd

SNAPSHOT = pd.Timestamp("2026-11-01")  # per README

CHANNEL_MAP = {
    "admin bulk upload": "Admin bulk upload", "organization invite": "Organization invite",
    "newsletter": "Newsletter", "email": "Newsletter",
    "organic search": "Organic search", "organic": "Organic search", "google": "Organic search",
    "paid ads": "Paid ads", "paid": "Paid ads", "ads": "Paid ads",
    "social media": "Social media", "social": "Social media", "instagram": "Social media",
    "referral": "Referral", "friend": "Referral",
}
COUNTRY_MAP = {"ng": "Nigeria", "gh": "Ghana", "in": "India", "ke": "Kenya",
               "uk": "United Kingdom", "usa": "United States"}


def load(raw: Path, name: str) -> pd.DataFrame:
    # Files are JSON arrays (one record per line). json.load is fine at this size (~300 MB max).
    with open(raw / f"{name}.json", encoding="utf-8") as f:
        return pd.DataFrame(json.load(f))


def clean_learners(df, log):
    df = df.copy()
    df["learner_type"] = df.learner_type.str.strip().str.title()
    df["acquisition_channel"] = (df.acquisition_channel.str.strip().str.lower()
                                 .map(CHANNEL_MAP).fillna("Other"))
    c = df.country.str.strip()
    df["country"] = c.str.lower().map(COUNTRY_MAP).fillna(c.str.title())
    df["country"] = df.country.replace({"South Africa": "South Africa"})
    df["prior_experience"] = df.prior_experience.fillna("Unknown")
    df["weekly_hours_goal_missing"] = df.weekly_hours_goal.isna()
    df["weekly_hours_goal"] = df.weekly_hours_goal.fillna(
        df.weekly_hours_goal.median())
    df["signup_date"] = pd.to_datetime(df.signup_date)
    # PII not needed for modelling
    df = df.drop(columns=["full_name", "email"])
    log["learners_channel_levels"] = df.acquisition_channel.nunique()
    return df


def clean_activity(df, log):
    n0 = len(df)
    df = df.copy()
    df["activity_type"] = df.activity_type.str.strip().str.lower()
    df["ts"] = pd.to_datetime(df.activity_date, utc=True).dt.tz_localize(None)
    # drop post-snapshot stragglers
    df = df[df.ts <= SNAPSHOT + pd.Timedelta(days=1)]
    log["activity_after_snapshot_dropped"] = n0 - len(df)
    n1 = len(df)
    df = df.drop_duplicates(["learner_id", "ts", "activity_type", "module_id"])
    log["activity_duplicates_dropped"] = n1 - len(df)
    df["duration_missing"] = df.duration_minutes.isna()
    # Cap extreme sessions at 240 min (keeps the signal, limits outlier leverage)
    log["activity_duration_capped"] = int((df.duration_minutes > 240).sum())
    df["duration_minutes"] = df.duration_minutes.fillna(0).clip(upper=240)
    return df.drop(columns=["activity_date"])


def clean_progress(df, log):
    df = df.copy()
    df["started_at"] = pd.to_datetime(
        df.started_at, utc=True).dt.tz_localize(None)
    df["completed_at"] = pd.to_datetime(
        df.completed_at, utc=True).dt.tz_localize(None)
    df["status"] = df.status.str.strip().str.lower().str.replace(" ", "_")
    log["progress_time_spent_capped"] = int(
        (df.time_spent_minutes > 1200).sum())
    df["time_spent_minutes"] = df.time_spent_minutes.clip(upper=1200)
    return df


def main(raw, out):
    raw, out = Path(raw), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    log = {}

    learners = clean_learners(load(raw, "Learners"), log)
    enroll = load(raw, "Enrollments")
    for c in ["enrolled_date", "completion_date", "last_activity_date"]:
        enroll[c] = pd.to_datetime(enroll[c])
    activity = clean_activity(load(raw, "Learner_Activity"), log)
    progress = clean_progress(load(raw, "Module_Progress"), log)
    assess = load(raw, "Assessments")
    assess["assessed_at"] = pd.to_datetime(
        assess.assessed_at, utc=True).dt.tz_localize(None)
    sessions = load(raw, "Mentorship_Sessions")
    sessions["session_date"] = pd.to_datetime(
        sessions.session_date, utc=True).dt.tz_localize(None)
    sessions["session_type"] = sessions.session_type.str.strip().str.lower()

    # Reference tables
    modules, pathways = load(raw, "Modules"), load(raw, "Pathways")
    cohorts, orgs, mentors = load(raw, "Cohorts"), load(
        raw, "Organizations"), load(raw, "Mentors")

    # Activity has no enrollment_id; map module -> pathway so activity can be tied to an
    # enrollment even for learners enrolled in more than one pathway.
    activity = activity.merge(
        modules[["module_id", "pathway_id"]], on="module_id", how="left")

    tables = dict(learners=learners, enrollments=enroll, activity=activity, progress=progress,
                  assessments=assess, sessions=sessions, modules=modules, pathways=pathways,
                  cohorts=cohorts, organizations=orgs, mentors=mentors)
    for name, df in tables.items():
        df.to_parquet(out / f"{name}.parquet", index=False)
        log[f"rows_{name}"] = len(df)

    log["enroll_status"] = enroll.status.value_counts().to_dict()
    json.dump(log, open(out / "dq_report.json", "w"), indent=2, default=str)
    print(json.dumps(log, indent=2, default=str))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/processed")
    a = ap.parse_args()
    main(a.raw, a.out)
