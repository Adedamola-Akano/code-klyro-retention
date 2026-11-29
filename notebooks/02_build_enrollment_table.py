"""
Code Klyro Master - Step 2: build the learner-pathway table (one row per enrollment).

Reads the Parquet files from Step 1 and writes data/processed/enrollment_base.parquet.
No prediction logic here - this is the foundation for the weekly snapshots in Step 3.

Usage:
    python notebooks/02_build_enrollment_table.py
"""
import argparse
from pathlib import Path
import pandas as pd

SNAPSHOT = pd.Timestamp("2026-11-01")
DROPOUT_GAP_DAYS = 21  # README definition: no activity for 21+ days while incomplete


def main(proc):
    proc = Path(proc)
    enroll = pd.read_parquet(proc / "enrollments.parquet")
    learners = pd.read_parquet(proc / "learners.parquet")
    activity = pd.read_parquet(proc / "activity.parquet")
    modules = pd.read_parquet(proc / "modules.parquet")
    pathways = pd.read_parquet(proc / "pathways.parquet")
    cohorts = pd.read_parquet(proc / "cohorts.parquet")
    orgs = pd.read_parquet(proc / "organizations.parquet")

    # 1) Rebuild activity summary per learner AND pathway (the stored last_activity_date is unreliable)
    act = (activity.groupby(["learner_id", "pathway_id"])
           .agg(first_activity=("ts", "min"),
                last_activity=("ts", "max"),
                n_activity_events=("ts", "size"))
           .reset_index())

    df = enroll.merge(act, on=["learner_id", "pathway_id"], how="left")

    # 2) Learner attributes (name/email already removed in Step 1)
    df = df.merge(learners.drop(
        columns=["org_id", "cohort_id"]), on="learner_id", how="left")
    lc = learners[["learner_id", "org_id", "cohort_id"]]
    df = df.merge(lc, on="learner_id", how="left")

    # 3) Pathway, cohort and organisation context
    df = df.merge(pathways[["pathway_id", "pathway_name",
                  "est_duration_weeks"]], on="pathway_id", how="left")
    n_mod = modules.groupby("pathway_id").size().rename(
        "n_modules_in_pathway").reset_index()
    df = df.merge(n_mod, on="pathway_id", how="left")
    df = df.merge(cohorts[["cohort_id", "start_date", "mentor_ratio"]]
                  .rename(columns={"start_date": "cohort_start_date"}), on="cohort_id", how="left")
    df = df.merge(orgs[["org_id", "industry"]].rename(columns={"industry": "org_industry"}),
                  on="org_id", how="left")

    # 4) Flags
    df["is_org_learner"] = df.org_id.notna()
    df["never_started"] = df.n_activity_events.isna()
    df["n_activity_events"] = df.n_activity_events.fillna(0).astype(int)
    df["n_enrollments_for_learner"] = df.groupby(
        "learner_id").enrollment_id.transform("size")
    df["multi_pathway_learner"] = df.n_enrollments_for_learner > 1

    # 5) Outcome timing (used later for leak-free labels)
    #    dropped   -> estimated dropout date = last real activity + 21 days (or enrolment + 21 if never started)
    #    completed -> completion_date
    #    active    -> still observed at the snapshot date
    base = df.last_activity.fillna(df.enrolled_date)
    df["est_dropout_date"] = pd.NaT
    m = df.status == "dropped"
    df.loc[m, "est_dropout_date"] = base[m] + \
        pd.Timedelta(days=DROPOUT_GAP_DAYS)
    df["outcome_date"] = df.completion_date
    df.loc[m, "outcome_date"] = df.est_dropout_date[m]
    df["days_since_last_activity_at_snapshot"] = (
        SNAPSHOT - df.last_activity).dt.days
    df["days_enrolled_at_snapshot"] = (SNAPSHOT - df.enrolled_date).dt.days

    # 6) Checks
    print("rows:", len(df), "| unique enrollment_id:", df.enrollment_id.nunique())
    print("never started:", int(df.never_started.sum()))
    print("\nstatus counts:\n", df.status.value_counts().to_string())
    print("\nnever_started by status:\n",
          df[df.never_started].status.value_counts().to_string())
    pre = (df.first_activity < df.enrolled_date).sum()
    print("\nenrollments whose first activity is before enrolled_date:", int(pre))
    late = ((df.status == "dropped") & (df.est_dropout_date > SNAPSHOT)).sum()
    print("dropped with estimated dropout date after snapshot:", int(late))
    print("\ndropout rate by pathway:\n", df.groupby(
        "pathway_name").dropout_flag.mean().round(3).to_string())

    df.to_parquet(proc / "enrollment_base.parquet", index=False)
    print("\nsaved:", proc / "enrollment_base.parquet",
          "| columns:", df.shape[1])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--proc", default="data/processed")
    main(ap.parse_args().proc)
