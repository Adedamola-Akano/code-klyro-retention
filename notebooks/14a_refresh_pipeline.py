"""
Code Klyro Master - Step 14a: refresh the whole project with the project-submission inputs (version 1.1).

Runs, in order, every step that depends on the new inputs, stops at the first error, saves each step's output in
logs/refresh/, and ends with ONE summary page to check. Steps 01, 02 and 03a are unchanged and are not re-run.

    01b ingest projects -> 03b features -> 04a split + baseline -> 04b LightGBM -> 05a time check -> 06a random forest
    -> 06b tuning (final model) -> 07a score + explain -> 07b 25 Oct comparison -> 08a test report + fairness
    -> 09a app list -> 10a package app -> 12a data dictionary (only if openpyxl is installed)

Usage (from the project root):
    python notebooks/14a_refresh_pipeline.py
If a step fails, fix the cause and resume with:  python notebooks/14a_refresh_pipeline.py --start-at 06b
"""
import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

STEPS = [
    ("01b", "01b_ingest_projects.py", []),
    ("03b", "03b_build_features.py", []),
    ("04a", "04a_split_and_baseline.py", []),
    ("04b", "04b_train_lightgbm.py", []),
    ("05a", "05a_time_check_and_bands.py", []),
    ("06a", "06a_random_forest.py", []),
    ("06b", "06b_tune_lightgbm.py", ["--trials", "4"]),
    ("07a", "07a_score_and_explain.py", []),
    ("07b", "07b_compare_asof.py", []),
    ("08a", "08a_fairness_and_final_report.py", []),
    ("09a", "09a_build_app_list.py", []),
    ("10a", "10a_package_for_app.py", []),
    ("12a", "12a_build_data_dictionary.py", []),
]


def grep(log, text):
    for line in Path(log).read_text(encoding="utf-8", errors="replace").splitlines():
        if text in line:
            return line.strip()
    return "(line not found)"


def summary(root, logs):
    print("\n" + "=" * 78 + "\nREFRESH SUMMARY - version 1.1 (project-submission inputs)\n" + "=" * 78)
    f = pd.read_parquet(root / "data/processed/features_30d.parquet")
    tr = f[~f.is_scoring]
    print(f"features_30d: {f.shape[1]} columns | training rows with a project submission: {(tr.proj_submissions > 0).mean():.1%}")
    meta = json.load(open(root / "model/lgbm_30d_meta.json"))
    print("model inputs:", len(meta["features"]))

    base = json.load(open(root / "model/baseline_metrics.json"))["test"]
    rf = json.load(open(root / "model/rf_metrics.json"))["test"]
    lg = json.load(open(root / "model/lgbm_metrics.json"))["test"]
    print("\nTEST ROC-AUC / PR-AUC by model:  logistic %.3f / %.3f | forest %.3f / %.3f | LightGBM %.3f / %.3f"
          % (base["ROC-AUC"], base["PR-AUC"], rf["ROC-AUC"], rf["PR-AUC"], lg["ROC-AUC"], lg["PR-AUC"]))
    print("  (13a test: LightGBM with project activity gave 0.8605 / 0.7264)")
    info = json.load(open(root / "model/lgbm_30d_final_info.json"))
    print(f"final model: {'tuned settings' if info['tuned'] else 'original settings kept'} | trees {info['trees']}")

    r = json.load(open(root / "model/final_test_report.json"))
    print("\nFINAL TEST REPORT (held-out learners)")
    for k in ["ROC-AUC", "PR-AUC", "Brier score", "precision at top 10%", "recall at top 10%",
              "lift at the Priority cut (precision / base rate)"]:
        print(f"  {k:52s} {r[k]:.3f}")
    fr = pd.read_csv(root / "model/fairness_by_group.csv")
    rev = fr[fr.review == "REVIEW"]
    print("  groups marked REVIEW:", "; ".join(f"{a}={b}" for a, b in zip(rev.group, rev.level)) or "none")
    print("  largest recall gap (points):", round(fr["recall gap (pts)"].abs().max(), 1))

    app = pd.read_parquet(root / "data/processed/at_risk_app_list.parquet")
    print(f"\nLIST: {len(app):,} learners | mean risk score {app.risk_score.mean():.3f}")
    print("  tiers:", app.risk_tier.value_counts().to_dict())
    print("  confidence:", app.confidence.value_counts().to_dict())
    pri = app[app.risk_tier == "Priority"]
    print("  Priority by pathway:", pri.pathway_name.value_counts().to_dict())
    print("  Priority main driver area:", pri.main_driver_area.value_counts().to_dict())
    print("  Priority silent 14 days or fewer: %.0f%%" % (100 * (pri.days_since_last_activity <= 14).mean()))
    print("  top 5:", [(int(a), int(b), round(float(c), 3)) for a, b, c in zip(app.head(5)["rank"], app.head(5).learner_id, app.head(5).risk_score)])

    print("\nCHECKS FROM THE LOGS")
    print("  07a:", grep(logs / "08_07a_score_and_explain.log", "explanation check"))
    print("  07b:", grep(logs / "09_07b_compare_asof.log", "feature rebuild check"))
    print("\nSend me this page (or the logs/refresh folder) if anything looks off. Version 1.0 is safe in your GitHub history.")


def main(root, start_at):
    root = Path(root).resolve()
    logs = root / "logs" / "refresh"
    logs.mkdir(parents=True, exist_ok=True)
    ids = [s[0] for s in STEPS]
    if start_at and start_at not in ids:
        sys.exit(f"--start-at must be one of: {', '.join(ids)}")
    todo = STEPS[ids.index(start_at):] if start_at else STEPS
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    t_all = time.time()
    for n, (sid, script, args) in enumerate(todo, 1):
        idx = ids.index(sid) + 1
        label = f"[{n}/{len(todo)}] {script}"
        if sid == "12a" and importlib.util.find_spec("openpyxl") is None:
            print(f"{label} ... skipped (run 'pip install openpyxl' to rebuild the data dictionary)")
            continue
        log = logs / f"{idx:02d}_{script[:-3]}.log"
        print(f"{label} ...", end=" ", flush=True)
        t0 = time.time()
        res = subprocess.run([sys.executable, str(root / "notebooks" / script), *args], cwd=root, env=env,
                             capture_output=True, text=True, encoding="utf-8", errors="replace")
        log.write_text(res.stdout + ("\n--- STDERR ---\n" + res.stderr if res.stderr else ""), encoding="utf-8")
        if res.returncode != 0:
            print(f"FAILED after {time.time() - t0:.0f}s")
            tail = (res.stderr or res.stdout).strip().splitlines()[-25:]
            print("\n".join("    " + t for t in tail))
            sys.exit(f"\nStopped at {sid}. Full log: {log}\nFix the cause, then resume with: "
                     f"python notebooks/14a_refresh_pipeline.py --start-at {sid}")
        print(f"done in {time.time() - t0:.0f}s")
    print(f"\nAll steps finished in {(time.time() - t_all) / 60:.1f} minutes.")
    summary(root, logs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--start-at", default=None)
    a = ap.parse_args()
    main(a.root, a.start_at)
