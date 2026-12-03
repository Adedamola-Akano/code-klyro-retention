"""
Code Klyro Master - Learner Retention app (Streamlit).

Reads the files prepared by the pipeline (see 10a_package_for_app.py):
    data/at_risk_app_list.parquet
    model/final_test_report.json, model/calibration_by_decile.csv, model/fairness_by_group.csv

Run:
    streamlit run app/app.py
"""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

BASE = Path(__file__).parent
st.set_page_config(page_title="Code Klyro - Learner Retention", page_icon="🎯", layout="wide")


def data_stamp():
    """Changes whenever a data file changes, so a new weekly list is never hidden by an old cached copy."""
    files = [BASE / "data" / "at_risk_app_list.parquet", BASE / "model" / "final_test_report.json",
             BASE / "model" / "calibration_by_decile.csv", BASE / "model" / "fairness_by_group.csv"]
    return tuple(round(f.stat().st_mtime) for f in files)


@st.cache_data
def load(stamp):
    df = pd.read_parquet(BASE / "data" / "at_risk_app_list.parquet")
    rep = json.load(open(BASE / "model" / "final_test_report.json"))
    cal = pd.read_csv(BASE / "model" / "calibration_by_decile.csv")
    fair = pd.read_csv(BASE / "model" / "fairness_by_group.csv")
    return df, rep, cal, fair


df, rep, cal, fair = load(data_stamp())
NEEDED = ["organisation", "cohort", "country", "learner_type", "signup_date", "last_mentor"]
if [c for c in NEEDED if c not in df.columns]:
    st.error("The list file in this app is out of date (it lacks: " + ", ".join(c for c in NEEDED if c not in df.columns)
             + "). Rebuild it with notebooks/14a_refresh_pipeline.py --start-at 09a, push to GitHub, "
             "and reboot the app from 'Manage app'.")
    st.stop()
for c in ["reason_1", "reason_2", "reason_3", "main_driver_area"]:
    df[c] = df[c].fillna("")
INDIV = "Individual learner"
df["organisation"] = df.organisation.fillna(INDIV)
df["cohort"] = df.cohort.fillna("-")
df["country"] = df.country.fillna("Unknown")
df["last_mentor"] = df.last_mentor.fillna("-")

st.title("🎯 Code Klyro - Learner Retention")
st.caption("Ranks active learners by their risk of disengaging in the next 30 days, and says why. "
           "Demo data is simulated. The learner ID is the identifier; no learner names or emails are shown.")

# ------------------------------ Sidebar: capacity and filters ------------------------------
with st.sidebar:
    st.header("Weekly capacity")
    mentors = st.number_input("Mentors", min_value=1, value=100, step=1)
    per_mentor = st.number_input("Learners each mentor can follow up per week", min_value=1, value=22, step=1)
    capacity = int(mentors * per_mentor)
    st.metric("Weekly follow-up capacity", f"{capacity:,} learners")
    limit_to_capacity = st.checkbox("Show only the top learners that fit my capacity", value=False)

    st.header("Filters")
    tiers = st.multiselect("Risk tier", ["Priority", "Watch", "Standard"], default=["Priority"])
    st.caption("Tiers follow capacity: Priority = top 10% by risk, Watch = next 10%, Standard = the rest. "
               "A Standard learner can still have a high score.")
    conf_opts = sorted(df.confidence.unique())
    conf = st.multiselect("Confidence", conf_opts, default=conf_opts)
    pathways = st.multiselect("Pathway", sorted(df.pathway_name.dropna().unique()),
                              default=sorted(df.pathway_name.dropna().unique()))
    ltype = st.selectbox("Learner type", ["All learner types"] + sorted(df.learner_type.dropna().unique()))
    country = st.selectbox("Country", ["All countries"] + sorted(df.country.unique()))
    orgs = sorted(o for o in df.organisation.unique() if o != INDIV)
    org_choice = st.selectbox("Organisation", ["All learners", "Organisation learners only",
                                               "Individual learners only"] + orgs)
    areas = st.multiselect("Main driver", [a for a in sorted(df.main_driver_area.unique()) if a],
                           default=[a for a in sorted(df.main_driver_area.unique()) if a])
    min_score = st.slider("Minimum risk score", 0.0, 1.0, 0.0, 0.01)
    max_silent = st.slider("Max days since last activity", 0, int(df.days_since_last_activity.max()),
                           int(df.days_since_last_activity.max()))
    search = st.text_input("Find a learner (ID, organisation or cohort)")

view = df[df.risk_tier.isin(tiers) & df.confidence.isin(conf) & df.pathway_name.isin(pathways)
          & (df.risk_score >= min_score) & (df.days_since_last_activity <= max_silent)
          & (df.main_driver_area.isin(areas) | (df.main_driver_area == ""))]
if ltype != "All learner types":
    view = view[view.learner_type == ltype]
if country != "All countries":
    view = view[view.country == country]
if org_choice == "Organisation learners only":
    view = view[view.organisation != INDIV]
elif org_choice == "Individual learners only":
    view = view[view.organisation == INDIV]
elif org_choice != "All learners":
    view = view[view.organisation == org_choice]
if search.strip():
    q = search.strip()
    hit = (view.learner_id.astype(str).str.contains(q, case=False, regex=False)
           | view.organisation.str.contains(q, case=False, regex=False)
           | view.cohort.str.contains(q, case=False, regex=False))
    view = view[hit]
view = view.sort_values("rank")
if limit_to_capacity:
    view = view.head(capacity)

tab_list, tab_detail, tab_model = st.tabs(["At-risk list", "Learner detail", "About the model"])

# ------------------------------ Tab 1: list ------------------------------
with tab_list:
    st.warning("**Data note:** activity in the final week before the snapshot (25-31 Oct) is much lower than earlier "
               "weeks. It is not yet confirmed whether that week is complete. Learners marked "
               "**'Check first'** rose in risk only in that last week - verify before contacting them.")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Active learners scored", f"{len(df):,}")
    k2.metric("Priority tier", f"{(df.risk_tier == 'Priority').sum():,}")
    k3.metric("Confirmed (high risk on both dates)", f"{df.confidence.str.startswith('Confirmed').sum():,}")
    k4.metric("Shown with current filters", f"{len(view):,}")
    st.caption(f"Capacity: {capacity:,} learners per week ({mentors} mentors x {per_mentor}). "
               + ("The list below fits within capacity." if len(view) <= capacity
                  else f"The list below is {len(view) - capacity:,} learners over capacity - tighten the filters or "
                       "tick 'Show only the top learners that fit my capacity'."))
    if view.empty:
        st.info("No learners match these filters. Tip: the Standard tier only holds learners labelled "
                "'Not flagged on 1 Nov', so keep that option ticked under Confidence. You can also widen "
                "the other filters or clear the learner ID search.")
    show = view[["rank", "learner_id", "pathway_name", "organisation", "cohort", "country", "learner_type",
                 "signup_date", "risk_score", "risk_tier", "confidence", "days_since_last_activity",
                 "reason_1", "reason_2", "reason_3", "suggested_action", "last_mentor"]]
    st.dataframe(show, width="stretch", hide_index=True, height=520,
                 column_config={
                     "risk_score": st.column_config.ProgressColumn("Risk score", min_value=0, max_value=1, format="%.2f"),
                     "days_since_last_activity": st.column_config.NumberColumn("Days silent"),
                     "pathway_name": "Pathway", "organisation": "Organisation", "cohort": "Cohort",
                     "country": "Country", "learner_type": "Learner type",
                     "signup_date": st.column_config.DateColumn("Signed up", format="YYYY-MM-DD"),
                     "last_mentor": "Last mentor",
                     "risk_tier": "Tier", "confidence": "Confidence",
                     "learner_id": "Learner ID", "rank": "Rank",
                     "reason_1": "Reason 1", "reason_2": "Reason 2", "reason_3": "Reason 3",
                     "suggested_action": "Suggested action"})
    st.download_button("⬇️ Download this list (CSV)", show.to_csv(index=False).encode("utf-8"),
                       file_name="at_risk_list.csv", mime="text/csv")

# ------------------------------ Tab 2: detail ------------------------------
with tab_detail:
    if view.empty:
        st.info("No learners match the current filters.")
    else:
        opts = view.head(500)
        labels = {r.enrollment_id: f"Learner {r.learner_id} - {r.pathway_name} - rank {r.rank}"
                  for r in opts.itertuples()}
        choice = st.selectbox("Choose a learner (top 500 of the current list)", list(labels), format_func=labels.get)
        r = df[df.enrollment_id == choice].iloc[0]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Risk score", f"{r.risk_score:.2f}")
        c2.metric("Rank", f"{int(r['rank']):,} of {len(df):,}")
        c3.metric("Tier", r.risk_tier)
        c4.metric("Days since last activity", int(r.days_since_last_activity))
        st.markdown(f"**Pathway:** {r.pathway_name}  \n**Confidence:** {r.confidence}  \n"
                    f"**Organisation:** {r.organisation}  \n**Cohort:** {r.cohort}  \n"
                    f"**Country:** {r.country}  \n**Learner type:** {r.learner_type}  \n"
                    f"**Signed up:** {r.signup_date:%d %b %Y}  \n**Last mentor:** {r.last_mentor}")
        if pd.notna(r.score_oct25):
            diff = r.risk_score - r.score_oct25
            if abs(diff) < 0.005:
                st.metric("Risk score vs a week earlier (25 Oct)", f"{r.risk_score:.2f}",
                          delta="no change", delta_color="off", delta_arrow="off")
            else:
                st.metric("Risk score vs a week earlier (25 Oct)", f"{r.risk_score:.2f}",
                          delta=f"{diff:+.2f} since 25 Oct", delta_color="inverse")
        st.subheader("Why this learner is flagged")
        for t in [r.reason_1, r.reason_2, r.reason_3]:
            if t:
                st.markdown(f"- {t}")
        st.subheader("Suggested next step")
        st.info(r.suggested_action)
        st.caption("Reasons describe what the model weighs most for this learner. They are not proven causes. "
                   "Suggested actions follow simple rules and are for mentors to judge.")

# ------------------------------ Tab 3: model ------------------------------
with tab_model:
    st.subheader("How well does it work?")
    st.caption(f"Measured on {rep['test learners']:,} learners the model never saw during training or tuning.")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("ROC-AUC", f"{rep['ROC-AUC']:.3f}")
    m2.metric("PR-AUC", f"{rep['PR-AUC']:.3f}")
    m3.metric("Precision, top 10%", f"{rep['precision at top 10%']:.0%}")
    m4.metric("Recall, top 10%", f"{rep['recall at top 10%']:.0%}")
    st.markdown(
        f"- Of the learners the Priority cut flags, about **{rep['precision at top 10%']:.0%}** really drop out within "
        f"30 days without help, and the cut catches about **{rep['recall at top 10%']:.0%}** of all dropouts.\n"
        "- Predicted risk matches what actually happened (chart below), so a score of 0.4 means roughly a 40% chance.")
    st.line_chart(cal.set_index("decile")[["predicted", "actual"]], height=260)
    st.caption("Learners grouped into 10 equal bands by risk (10 = highest). Lines close together = well calibrated.")

    st.subheader("Is it fair across groups?")
    st.caption("At the same Priority cut-off. 'Recall' = share of each group's real dropouts that were flagged. "
               "REVIEW = worth a look, not proof of unfairness.")
    fs = fair[["group", "level", "learners", "actual rate", "predicted rate", "flag rate", "recall",
               "recall gap (pts)", "review"]].fillna("")
    st.dataframe(fs, width="stretch", hide_index=True, height=380)

    st.subheader("Definitions and limits")
    st.markdown(
        "- **Dropout:** no learning activity for 21 days while the pathway is incomplete.\n"
        "- **Prediction window:** 30 days ahead.\n"
        "- **Priority tier:** the top 10% of learners by risk (about 22 per mentor per week with 100 mentors).\n"
        "- **Limits:** the data is simulated; the final week of data is unusually thin and not yet confirmed complete; "
        "the model finds learners who look like past dropouts and does not prove why anyone leaves; "
        "with one global cut-off, organisation learners are flagged less often because they drop out less often.")
