# Code Klyro - Learner Retention app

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
