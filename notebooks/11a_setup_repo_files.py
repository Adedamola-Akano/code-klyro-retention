"""
Code Klyro Master - Step 11a: prepare the whole project folder for GitHub.

Writes three files in the PROJECT ROOT (the folder that contains notebooks/, data/, model/, app/):
    .gitignore                 keeps the raw JSON (too big, and holds fictional names/emails) and caches out of GitHub
    README.md                  project overview, results, how to reproduce, how to run the app
    requirements-pipeline.txt  packages needed to re-run the pipeline (the app has its own app/requirements.txt)

Existing files are NOT overwritten unless you pass --force.

Usage (from the project root):
    python notebooks/11a_setup_repo_files.py
"""
import argparse
from pathlib import Path

GITIGNORE = """# Raw source data: too large for GitHub (Learner_Activity.json is ~280 MB) and holds fictional names/emails
data/raw/
data/clean/

# Run logs from the refresh script
logs/

# Python
__pycache__/
*.pyc
.venv/
venv/
.ipynb_checkpoints/

# Secrets (never commit these)
.env
.streamlit/secrets.toml

# OS and editor files
.DS_Store
Thumbs.db
"""

REQUIREMENTS = """pandas
pyarrow
numpy
scikit-learn
lightgbm
streamlit>=1.50
"""

README = """# Code Klyro Master - Learner Retention Engine

Documentation: [Model card](docs/MODEL_CARD.md) | [Data dictionary](docs/Code_Klyro_Data_Dictionary.xlsx)

Data Scientist workstream of the Code Klyro Master retention project: a model that predicts which active
learners are likely to disengage in the next 30 days, explains why, and ranks them for mentor follow-up.
Delivered as a Streamlit app. **Version 1.1.**

> The dataset is **simulated** (see the dataset README). Names, emails and activity are fictional.

## What it does

- **Dropout definition:** no learning activity for 21+ days while the pathway is incomplete.
- **Prediction:** probability of reaching dropout within the next **30 days**, scored weekly per learner and pathway.
- **Output:** a ranked list of the 21,721 active learners with three plain-English reasons, a confidence label
  and a suggested next step. The **Priority tier is the top 10%** (2,172 learners, about 22 per mentor per week
  with 100 mentors).

## Results (held-out test learners, never used for training or tuning)

| Measure | Value |
|---|---|
| ROC-AUC | 0.861 |
| PR-AUC | 0.727 |
| Brier score | 0.071 (a no-skill model scores 0.130) |
| Precision at the Priority cut (top 10%) | 0.829 |
| Recall at the Priority cut (top 10%) | 0.542 |
| Lift at the Priority cut | 5.4x the base rate |

Model comparison on the same test learners (ROC-AUC): logistic regression 0.790, random forest 0.846,
**LightGBM 0.861** (tuning added nothing meaningful). Trained on early weeks and tested on later weeks the model
holds up (0.855). Predicted risk matches observed dropout across risk deciles and across groups.
Fairness checks (pathway, learner type, country, prior experience, channel, organisation vs individual, mentor):
recall gaps are all under 7 points; see `model/fairness_by_group.csv`.

Version 1.1 added three project-submission inputs, which lifted test PR-AUC from 0.714 to 0.727.

## Repository layout

```
notebooks/        numbered pipeline scripts (01 ... 11a)
data/processed/   cleaned tables, features, scores and the ranked lists (no names or emails)
model/            trained LightGBM model, metrics, calibration and fairness results
app/              self-contained Streamlit app (app.py, data, model, requirements.txt)
docs/             project documents
```

`data/raw/` (the source JSON files) is **not** in this repository: the activity file alone is ~280 MB.

## Reproduce the pipeline

1. `pip install -r requirements-pipeline.txt`
2. Put the 17 source JSON files in `data/raw/`.
3. Run from the project root, in order:

| Step | Command | What it does |
|---|---|---|
| 1 | `python notebooks/01_ingest_clean.py --raw data/raw --out data/processed` | Clean the JSON into Parquet tables |
| 1b | `python notebooks/01b_ingest_projects.py --raw data/raw --out data/processed` | Project submissions (model inputs) |
| 2 | `python notebooks/02_build_enrollment_table.py` | One row per learner and pathway |
| 3a | `python notebooks/03a_build_snapshots.py` | Weekly snapshots and the 30-day label |
| 3b | `python notebooks/03b_build_features.py` | Point-in-time features (no leakage), including project inputs |
| 4a | `python notebooks/04a_split_and_baseline.py` | Learner-level split and logistic baseline |
| 4b | `python notebooks/04b_train_lightgbm.py` | LightGBM model |
| 5a | `python notebooks/05a_time_check_and_bands.py` | Time-based test and performance by days silent |
| 6a | `python notebooks/06a_random_forest.py` | Random forest comparison |
| 6b | `python notebooks/06b_tune_lightgbm.py` | Tuning (final model) |
| 7a | `python notebooks/07a_score_and_explain.py` | Score and explain active learners |
| 7b | `python notebooks/07b_compare_asof.py` | Compare 25 Oct and 1 Nov lists, confidence labels |
| 8a | `python notebooks/08a_fairness_and_final_report.py` | Final test report, calibration, fairness |
| 9a | `python notebooks/09a_build_app_list.py` | App-ready list with distinct reasons |
| 10a | `python notebooks/10a_package_for_app.py` | Package the app folder |
| 12a | `python notebooks/12a_build_data_dictionary.py` | Rebuild the data dictionary (needs openpyxl) |

After step 3a, everything from 01b onwards can be re-run in one go with `python notebooks/14a_refresh_pipeline.py`
(it stops at the first error and prints one summary page).
`13a_test_new_features.py` records the test that decided which extra inputs to adopt; it was run on version 1.0.

## Run the app

```
pip install -r app/requirements.txt
streamlit run app/app.py
```

Live app: _add the link here after deploying to Streamlit Community Cloud._

## Limitations

- Simulated data. Real learner data would need access control and privacy sign-off before use in any hosted app.
- The final week before the snapshot (25-31 Oct) is much thinner than earlier weeks and is not confirmed complete.
  Learners whose risk rose only in that week are labelled "Check first".
- The model finds learners who look like past dropouts; it does not prove why anyone leaves. Reasons and suggested
  actions are decision support for mentors.
- With one global cut-off, organisation learners are flagged less often because they drop out less often
  (recall 0.49 vs 0.55 for individuals). Whether to use per-client lists is a stakeholder decision.
- Dropout is defined by 21 days of silence, which needs sign-off from the Data Analyst and Business Analyst.
"""


def write(path, text, force):
    if path.exists() and not force:
        print(f"skipped (already exists): {path}")
        return
    path.write_text(text, encoding="utf-8")
    print(f"written: {path}")


def main(root, force):
    root = Path(root)
    if not (root / "notebooks").exists():
        raise SystemExit(f"'{root.resolve()}' does not look like the project root (no notebooks folder). "
                         "Run this from the folder that contains notebooks/, data/, model/ and app/.")
    write(root / ".gitignore", GITIGNORE, force)
    write(root / "README.md", README, force)
    write(root / "requirements-pipeline.txt", REQUIREMENTS, force)
    print("\nNext: git init, git add ., git status (check data/raw is NOT listed), git commit, git push.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--force", action="store_true", help="overwrite existing files")
    a = ap.parse_args()
    main(a.root, a.force)
