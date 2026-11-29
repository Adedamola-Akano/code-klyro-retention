"""
Code Klyro Master - Step 10a: package the model and data into a self-contained app folder.

Creates (default) app/ :
    app/app.py                      the Streamlit app (copied from this folder)
    app/data/at_risk_app_list.parquet
    app/model/final_test_report.json, calibration_by_decile.csv, fairness_by_group.csv
    app/model/lgbm_30d_final.txt, lgbm_30d_meta.json     the trained model + its preprocessing (categories, feature order)
    app/requirements.txt, app/README.md, app/.gitignore  (so the folder can be pushed to GitHub as it is)

The folder can be run locally or deployed as it is. Re-run this script after each weekly refresh of the list.

Usage:
    python notebooks/10a_package_for_app.py
"""
import argparse
import shutil
from pathlib import Path

REQUIREMENTS = "streamlit>=1.50\npandas\npyarrow\n"

README = """# Code Klyro - Learner Retention app

Run locally:
    pip install -r requirements.txt
    streamlit run app.py

Contents
- app.py                        Streamlit app (list, learner detail, model summary)
- data/at_risk_app_list.parquet Weekly ranked list (learner IDs only, no names or emails)
- model/lgbm_30d_final.txt      Trained LightGBM model (predicts dropout within 30 days)
- model/lgbm_30d_meta.json      Feature order and category lists the model expects
- model/*.json, *.csv           Test report, calibration and fairness results shown in the app

Weekly refresh: re-run the pipeline (features -> 07a -> 07b -> 09a), then re-run 10a_package_for_app.py.
Note: the model file is stored for reuse and re-scoring; the app itself only reads the prepared list.
"""


def main(proc, model, out):
    proc, model, out = Path(proc), Path(model), Path(out)
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "model").mkdir(parents=True, exist_ok=True)
    here = Path(__file__).parent

    copies = [(here / "app.py", out / "app.py"),
              (proc / "at_risk_app_list.parquet", out / "data" / "at_risk_app_list.parquet")]
    for name in ["final_test_report.json", "calibration_by_decile.csv", "fairness_by_group.csv",
                 "lgbm_30d_final.txt", "lgbm_30d_meta.json"]:
        copies.append((model / name, out / "model" / name))

    missing = [str(src) for src, _ in copies if not src.exists()]
    if missing:
        raise SystemExit("Missing files - run the earlier steps first:\n  " + "\n  ".join(missing))
    for src, dst in copies:
        shutil.copy2(src, dst)
        print(f"copied {src}  ->  {dst}  ({dst.stat().st_size / 1024:,.0f} KB)")
    (out / "requirements.txt").write_text(REQUIREMENTS)
    (out / "README.md").write_text(README)
    (out / ".gitignore").write_text("__pycache__/\n*.pyc\n.streamlit/secrets.toml\n.env\n")
    print("\nPackage ready in:", out.resolve())
    print("Run the app with:  streamlit run", out / "app.py")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--proc", default="data/processed")
    ap.add_argument("--model", default="model")
    ap.add_argument("--out", default="app")
    a = ap.parse_args()
    main(a.proc, a.model, a.out)
