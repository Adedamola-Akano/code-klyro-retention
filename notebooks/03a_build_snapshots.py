"""
Code Klyro Master - Step 3a: weekly snapshots + 30-day dropout label (no features yet).

A snapshot row = one enrollment that was still "in play" on a given weekly date S:
    enrolled on or before S, and not yet completed or dropped on S.
Label (dropout_30d) = 1 if the learner reaches dropout (last activity + 21 days)
    within the 30 days AFTER S, otherwise 0.

Training snapshots stop at (data snapshot date - 30 days) so every label is fully observed.
Scoring rows are the learners still active on the data snapshot date (2026-11-01); label is blank.

Usage:
    python notebooks/03a_build_snapshots.py [--horizon 30]
"""
import argparse
from pathlib import Path
import pandas as pd

SNAPSHOT = pd.Timestamp("2026-11-01")


def main(proc, horizon):
    proc = Path(proc)
    base = pd.read_parquet(proc / "enrollment_base.parquet")
    keep = ["enrollment_id", "learner_id", "pathway_id", "enrolled_date", "status",
            "outcome_date", "est_dropout_date"]
    b = base[keep].copy()

    last_train = SNAPSHOT - pd.Timedelta(days=horizon)
    dates = pd.date_range("2026-03-22", last_train, freq="7D")
    parts = []
    for s in dates:
        in_play = (b.enrolled_date <= s) & (
            b.outcome_date.isna() | (b.outcome_date > s))
        # dropped learners are "in play" until their dropout date; completed until completion
        r = b[in_play].copy()
        r["snapshot_date"] = s
        end = s + pd.Timedelta(days=horizon)
        r["dropout_30d"] = ((r.status == "dropped")
                            & (r.est_dropout_date > s) & (r.est_dropout_date <= end)).astype(int)
        r["is_scoring"] = False
        parts.append(r)

    # Scoring set: still active at the data snapshot date, no label
    sc = b[b.status == "active"].copy()
    sc["snapshot_date"] = SNAPSHOT
    sc["dropout_30d"] = pd.NA
    sc["is_scoring"] = True
    parts.append(sc)

    snap = pd.concat(parts, ignore_index=True)
    snap["days_enrolled"] = (snap.snapshot_date - snap.enrolled_date).dt.days
    # avoid leaking outcome columns
    snap = snap.drop(columns=["status", "outcome_date", "est_dropout_date"])

    tr = snap[~snap.is_scoring]
    print("training snapshot dates:", len(dates), "|",
          dates.min().date(), "to", dates.max().date())
    print("training rows:", len(tr), "| scoring rows:",
          int(snap.is_scoring.sum()))
    print("distinct learners-pathways in training:", tr.enrollment_id.nunique())
    print("dropout_30d positive rate (training):",
          round(tr.dropout_30d.astype(int).mean(), 4))
    print("\npositive rate by pathway:\n",
          tr.groupby("pathway_id").dropout_30d.apply(lambda x: x.astype(int).mean()).round(4).to_string())
    print("\nrows and positive rate by month:\n",
          tr.assign(m=tr.snapshot_date.dt.to_period("M"))
            .groupby("m").dropout_30d.agg(rows="size", pos=lambda x: round(x.astype(int).mean(), 4)).to_string())

    snap.to_parquet(proc / f"snapshots_{horizon}d.parquet", index=False)
    print("\nsaved:", proc / f"snapshots_{horizon}d.parquet")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--proc", default="data/processed")
    ap.add_argument("--horizon", type=int, default=30)
    a = ap.parse_args()
    main(a.proc, a.horizon)
