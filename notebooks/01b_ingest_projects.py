"""
Code Klyro Master - Step 01b: ingest the learner project submissions (Projects.json).

Writes data/processed/projects.parquet : one row per project submission (a resubmission is its own row), with the
pathway added through the project's module and the timestamp parsed (UTC). Submissions after the data snapshot are
dropped, as for activity. Needed by 03b_build_features.py (project-submission inputs, added in version 1.1).

Usage (from the project root):
    python notebooks/01b_ingest_projects.py --raw data/raw --out data/processed
"""
import argparse
import json
from pathlib import Path

import pandas as pd

SNAPSHOT = pd.Timestamp("2026-11-01")


def main(raw, out):
    raw, out = Path(raw), Path(out)
    P = pd.DataFrame(json.load(open(raw / "Projects.json", encoding="utf-8")))
    n0 = len(P)
    P["ts"] = pd.to_datetime(P.submitted_at, utc=True).dt.tz_localize(None)
    P = P.drop(columns=["submitted_at"])
    P = P[P.ts <= SNAPSHOT + pd.Timedelta(days=1)]
    mods = pd.read_parquet(out / "modules.parquet")[["module_id", "pathway_id"]]
    P = P.merge(mods, on="module_id", how="left")
    P["review_status"] = P.review_status.str.strip().str.lower()
    P = P[["project_id", "learner_id", "module_id", "pathway_id", "ts", "review_status", "rubric_score"]]
    P.to_parquet(out / "projects.parquet", index=False)
    print(f"projects: {n0:,} read | {n0 - len(P):,} dropped (after snapshot) | {len(P):,} saved | "
          f"{P.learner_id.nunique():,} learners | duplicate project_id: {int(P.project_id.duplicated().sum())} | "
          f"missing pathway: {int(P.pathway_id.isna().sum())}")
    print("review_status:", P.review_status.value_counts().to_dict())
    print("saved:", out / "projects.parquet")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/processed")
    a = ap.parse_args()
    main(a.raw, a.out)
