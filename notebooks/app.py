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
    tiers = st.multiselect("Risk tier", ["Priority", "Watch", "Standard"], default=["Priority"],
                           help="**Priority** = the 10% of learners with the highest risk (contact first).  \n"
                                "**Watch** = the next 10%.  \n**Standard** = everyone else.  \n"
                                "Tiers follow weekly capacity, not a fixed score. See the Filter guide tab for the score ranges.")
    st.caption("Tiers follow capacity: Priority = top 10% by risk, Watch = next 10%, Standard = the rest. "
               "A Standard learner can still have a high score.")
    conf_opts = sorted(df.confidence.unique())
    conf = st.multiselect("Confidence", conf_opts, default=conf_opts,
                          help="**Confirmed** = Priority on both 25 Oct and 1 Nov.  \n"
                               "**Likely** = Priority or Watch on both dates.  \n"
                               "**Check first** = high risk on 1 Nov but Standard on 25 Oct (verify before contacting).  \n"
                               "**Not flagged** = Standard on 1 Nov.  \nSee the Filter guide tab for more.")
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

tab_list, tab_detail, tab_model, tab_guide = st.tabs(["At-risk list", "Learner detail", "About the model", "Filter guide"])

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


# ------------------------------ Tab 4: filter guide ------------------------------
def guide_table(rows):
    t = pd.DataFrame(rows, columns=["Option", "What it means", "Learners in the full list"])
    st.dataframe(t, hide_index=True, width="stretch",
                 column_config={"Option": st.column_config.TextColumn(width="medium"),
                                "What it means": st.column_config.TextColumn(width="large"),
                                "Learners in the full list": st.column_config.TextColumn(width="small")})


def wide_table(columns, rows):
    st.dataframe(pd.DataFrame(rows, columns=columns), hide_index=True, width="stretch",
                 column_config={c: st.column_config.TextColumn(width=("small" if c.startswith("Learners") or c.startswith("Risk score") else
                                                                       "medium" if c == "Option" else "large")) for c in columns})


def count_of(series, value):
    return f"{int((series == value).sum()):,}"


with tab_guide:
    total = len(df)
    max_days = int(df.days_since_last_activity.max())
    st.subheader("How the filters work")
    st.markdown(
        "- The filters are in the **sidebar** on the left (on a phone, open it with the arrow at the top left).\n"
        "- **All filters apply together:** a learner is shown only if they match every one of them.\n"
        "- Where you can pick several options (Risk tier, Confidence, Pathway, Main driver), picking none shows nothing.\n"
        f"- The counts below are for the **full list of {total:,} learners**, before any filter is applied.\n"
        "- **Starting view:** Risk tier = Priority, all Confidence labels, all Pathways, all Main drivers, "
        "everything else on \"All\".")

    st.subheader("Weekly capacity (top of the sidebar)")
    st.dataframe(pd.DataFrame([
        ("Mentors", "How many mentors are available to follow up learners each week.", "100"),
        ("Learners each mentor can follow up per week", "How many learners one mentor can contact in a week.", "22"),
        ("Weekly follow-up capacity", "Calculated, not a filter: mentors x learners per mentor. It is the number of learners your team can reach in a week.", "2,200"),
        ("Show only the top learners that fit my capacity", "Tick it to keep only the highest-ranked learners, up to the weekly capacity, after all other filters are applied.", "Off")],
        columns=["Control", "What it does", "Starting value"]), hide_index=True, width="stretch")

    st.subheader("Risk tier (pick one or more)")
    st.caption("Learners are ranked by risk score and split by rank to fit mentor capacity. A tier is a rank band, "
               "not a fixed score, so a Standard learner can still have a high score.")
    rng = df.groupby("risk_tier").risk_score.agg(["min", "max"])

    def srange(t):
        return f"{rng.loc[t, 'min']:.2f} to {rng.loc[t, 'max']:.2f}" if t in rng.index else "-"

    wide_table(["Option", "Definition", "How it is decided", "Risk score range today", "Suggested use", "Learners in the full list"], [
        ("Priority", "The learners most likely to reach dropout in the next 30 days.",
         "All active learners are ranked by risk score. The top 10% are Priority.", srange("Priority"),
         "Contact this week. About 22 learners per mentor with 100 mentors.", count_of(df.risk_tier, "Priority")),
        ("Watch", "Learners at raised risk, just below Priority.",
         "The next 10% in the ranking.", srange("Watch"),
         "Contact after the Priority learners if there is time. They may move up next week.", count_of(df.risk_tier, "Watch")),
        ("Standard", "Everyone else.",
         "The remaining 80% in the ranking. It means outside this week's contact capacity, not 'low risk': right now the thin "
         "final week of data pushes many scores up, so Standard learners can score as high as "
         f"{rng.loc['Standard', 'max']:.2f}." if "Standard" in rng.index else "The remaining 80% in the ranking.",
         srange("Standard"), "No action needed this week. They are scored again next week.", count_of(df.risk_tier, "Standard"))])

    st.subheader("Confidence (pick one or more)")
    st.caption("How sure we are that a flag is real. The same learners were scored twice, using data up to 25 Oct and "
               "data up to 1 Nov, and the two results are compared.")
    CONF = {"Confirmed": ("Priority on both dates: the flag has held for a week.",
                          "In the top 10% (Priority) on both 25 Oct and 1 Nov.",
                          "Contact first. This flag does not depend on the thin final week."),
            "Likely": ("High risk on both dates.",
                       "In the top 20% (Priority or Watch) on both dates, but not Priority both times.",
                       "Contact next, once the Confirmed learners are covered."),
            "Check first": ("Risk rose only in the last week.",
                            "In the top 20% on 1 Nov but Standard on 25 Oct. The rise may be real, or may come from the thin final week of data.",
                            "Hold, or check quickly before contacting: is the learner really inactive?"),
            "Not flagged": ("Not in the top 20% on 1 Nov.",
                            "Standard tier on 1 Nov, whatever the 25 Oct result. Every Standard learner carries this label.",
                            "No action this week.")}
    order = list(CONF)
    labels = sorted(df.confidence.unique(), key=lambda c: next((order.index(k) for k in order if c.startswith(k)), 99))
    wide_table(["Option", "Definition", "How it is decided", "Suggested use", "Learners in the full list"],
               [(c, *next((v for k, v in CONF.items() if c.startswith(k)), ("", "", "")), count_of(df.confidence, c))
                for c in labels])

    st.subheader("Pathway (pick one or more)")
    st.caption("A learner enrolled in two pathways appears once for each.")
    guide_table([(pw, f"Learners enrolled in the {pw} pathway.", count_of(df.pathway_name, pw))
                 for pw in sorted(df.pathway_name.dropna().unique())])

    st.subheader("Learner type (dropdown)")
    LT = {"Student": "Learners recorded as students.", "Professional": "Learners recorded as working professionals.",
          "Organizational": "Learners who belong to a client organisation (the same learners as 'Organisation learners only' below)."}
    guide_table([("All learner types", "No filter on learner type.", f"{total:,}")] +
                [(t, LT.get(t, ""), count_of(df.learner_type, t)) for t in sorted(df.learner_type.dropna().unique())])

    st.subheader("Country (dropdown)")
    unknown_share = (df.country == "Unknown").mean()
    guide_table([("All countries", "No filter on country.", f"{total:,}")] +
                [(c, (f"Country missing in the source data (about {unknown_share:.0%} of learners)." if c == "Unknown"
                      else f"Learners in {c}."), count_of(df.country, c))
                 for c in df.country.value_counts().index])

    st.subheader("Organisation (dropdown)")
    org_counts = df[df.organisation != INDIV].organisation.value_counts()
    guide_table([
        ("All learners", "No filter on organisation.", f"{total:,}"),
        ("Organisation learners only", "Learners who belong to a client organisation.", f"{int(org_counts.sum()):,}"),
        ("Individual learners only", "Learners with no organisation (they signed up on their own).", count_of(df.organisation, INDIV)),
        ("A single organisation", f"Pick one client to see only its learners. {len(org_counts)} organisations have learners in the list.", "see below")])
    with st.expander(f"All {len(org_counts)} organisations you can pick, with their learner counts"):
        st.dataframe(org_counts.rename_axis("Organisation").reset_index(name="Learners in the full list"),
                     hide_index=True, width="stretch")

    st.subheader("Main driver (pick one or more)")
    st.caption("The area of the strongest reason the model gives for a learner's risk (shown as Reason 1 in the table).")
    MD = {"Recent activity": "Mostly how long since the learner was last active, and how much they have done in recent weeks.",
          "Progress": "Modules and projects: how many were started or completed, and how long since the last one.",
          "Assessments": "Assessment scores, and how many were failed.",
          "Mentor contact": "How long since the learner's last mentor session.",
          "Profile and history": "Background: for example the weekly hours goal and overall engagement so far."}
    rows = [(a, MD.get(a, ""), count_of(df.main_driver_area, a)) for a in MD if a in set(df.main_driver_area)]
    rows.append(("(no reason shown)", "No reason was strong enough to show. These learners stay visible whatever you pick here.",
                 count_of(df.main_driver_area, "")))
    guide_table(rows)

    st.subheader("Sliders and search")
    st.dataframe(pd.DataFrame([
        ("Minimum risk score", "Hides learners whose risk score is below this value. 0 shows everyone. Read scores as a ranking, not as a probability.", "0.00 to 1.00 (starts at 0.00)"),
        ("Max days since last activity", "Shows only learners whose last learning activity was at most this many days ago ('days silent'). Move it left to focus on learners who can still be reached early.", f"0 to {max_days} days (starts at {max_days})"),
        ("Find a learner (ID, organisation or cohort)", "Type part of a learner ID, an organisation name or a cohort name. It matches anywhere in the text and ignores capital letters.", "Empty = no search")],
        columns=["Control", "What it does", "Range"]), hide_index=True, width="stretch")

    st.subheader("Other controls")
    st.dataframe(pd.DataFrame([
        ("Choose a learner (Learner detail tab)", "Picks which learner the Learner detail tab shows. It lists the first 500 learners of your current filtered list, so narrow the filters or use the search box to reach someone further down."),
        ("Download this list (CSV)", "Saves the learners and columns currently shown in the table, after all filters.")],
        columns=["Control", "What it does"]), hide_index=True, width="stretch")
