"""
Code Klyro Master - Step 12a: build the data dictionary workbook (Excel) from the real pipeline files.

Sheets:  README | Definitions | Tables | Columns | Cleaning log | Known issues
Everything measurable (rows, missing %, value ranges, counts quoted in the issues) is calculated from the
files in data/processed when this script runs, so the workbook always matches the data.
Descriptions of SOURCE fields are inferred from column names and values (no source dictionary was supplied)
and are marked as such in the 'Basis' column - the data owner should confirm them.

Needs: pip install openpyxl   (only to re-generate; the finished .xlsx opens in Excel without it)

Usage (from the project root):
    python notebooks/12a_build_data_dictionary.py
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.properties import PageSetupProperties
from openpyxl.utils import get_column_letter

SNAPSHOT = pd.Timestamp("2026-11-01")
FONT = "Arial"

# --------------------------------------------------------------------------------------------------------------
# Table metadata
# --------------------------------------------------------------------------------------------------------------
SRC = "Cleaned source table"
DER = "Derived table"
OUT = "Model output"
TABLES = {
    # name: (file, layer, grain, built by, key, notes)
    "learners": ("learners.parquet", SRC, "One row per learner", "01_ingest_clean.py", "learner_id",
                 "Names and emails removed. Channel, type and country labels standardised."),
    "enrollments": ("enrollments.parquet", SRC, "One row per learner per pathway (an enrolment)", "01_ingest_clean.py",
                    "enrollment_id", "last_activity_date is the final value, so it is not used as a model input (see Known issues K4)."),
    "activity": ("activity.parquet", SRC, "One row per learning event (login, lesson view, exercise, project, forum)",
                 "01_ingest_clean.py", "activity_id",
                 "Duplicates removed; long durations capped. Has no enrollment_id: pathway added via the module."),
    "progress": ("progress.parquet", SRC, "One row per enrolment per module attempted", "01_ingest_clean.py",
                 "progress_id", "Time spent capped at 1,200 minutes."),
    "projects": ("projects.parquet", SRC, "One row per learner project submission (a resubmission is its own row)",
                 "01b_ingest_projects.py", "project_id",
                 "Five project modules. Submission dates feed the model; review status and rubric score are not model inputs."),
    "assessments": ("assessments.parquet", SRC, "One row per assessment attempt", "01_ingest_clean.py",
                    "assessment_id", "Linked to a learner and module (not to an enrolment)."),
    "sessions": ("sessions.parquet", SRC, "One row per mentor session", "01_ingest_clean.py", "session_id",
                 "Only learners flagged has_mentor have sessions."),
    "modules": ("modules.parquet", SRC, "One row per module", "01_ingest_clean.py", "module_id", "Reference table."),
    "pathways": ("pathways.parquet", SRC, "One row per learning pathway", "01_ingest_clean.py", "pathway_id",
                 "Reference table."),
    "cohorts": ("cohorts.parquet", SRC, "One row per client cohort", "01_ingest_clean.py", "cohort_id",
                "Dates are stored as text (YYYY-MM-DD)."),
    "organizations": ("organizations.parquet", SRC, "One row per client organisation", "01_ingest_clean.py", "org_id",
                      "Organisation names are fictional. Dates stored as text (YYYY-MM-DD)."),
    "mentors": ("mentors.parquet", SRC, "One row per mentor", "01_ingest_clean.py", "mentor_id",
                "Mentor names are fictional; not shown in the app."),
    "enrollment_base": ("enrollment_base.parquet", DER, "One row per learner per pathway (an enrolment)",
                        "02_build_enrollment_table.py", "enrollment_id",
                        "Enrolments joined to learner, pathway, cohort and organisation details, with real activity "
                        "dates and outcome dates. Columns ending 'at_snapshot' are NOT used as model inputs (they "
                        "would leak the outcome)."),
    "snapshots_30d": ("snapshots_30d.parquet", DER, "One row per enrolment per weekly snapshot date",
                      "03a_build_snapshots.py", "enrollment_id + snapshot_date",
                      "Training rows (22 Mar to 27 Sep 2026) plus the scoring rows (1 Nov 2026). Includes the label."),
    "features_30d": ("features_30d.parquet", DER, "One row per enrolment per weekly snapshot date",
                     "03b_build_features.py", "enrollment_id + snapshot_date",
                     "Snapshots plus model inputs. Every input uses only records dated BEFORE the snapshot date."),
    "learner_split": ("learner_split.parquet", DER, "One row per learner in the training data", "04a_split_and_baseline.py",
                      "learner_id", "Each learner is in exactly one of train / valid / test."),
    "at_risk_ranked": ("at_risk_ranked.parquet", OUT, "One row per active enrolment on 1 Nov 2026",
                       "07a_score_and_explain.py", "enrollment_id",
                       "First version of the list. Superseded by at_risk_app_list. Also saved as CSV."),
    "at_risk_compare": ("at_risk_compare.csv", OUT, "One row per active enrolment on 1 Nov 2026",
                        "07b_compare_asof.py", "enrollment_id",
                        "Scores on 25 Oct and 1 Nov side by side, with a confidence label. CSV only."),
    "at_risk_app_list": ("at_risk_app_list.parquet", OUT, "One row per active enrolment on 1 Nov 2026",
                         "09a_build_app_list.py", "enrollment_id",
                         "The list used by the Streamlit app and for Power BI. Also saved as CSV. Learner ID plus descriptive fields (organisation, cohort, country, learner type, signup date, last mentor); no learner names or emails."),
}
NOT_LOADED = {
    # file: (what one row is / who owns it, note)
    "Communication_Plan": ("Belongs to the Project Manager / Business Analyst work", "Not used by the model."),
    "Onboarding_Tasks": ("The CLIENT's onboarding plan: 15 tasks per organisation with planned and actual dates",
                         "Tested as model inputs in step 13a: no gain, so not used (K15)."),
    "Risk_Register": ("Belongs to the Project Manager / Business Analyst work", "Not used by the model."),
    "Stakeholder_Concerns": ("Belongs to the Project Manager / Business Analyst work", "Not used by the model."),
    "Stakeholders": ("Belongs to the Project Manager / Business Analyst work", "Not used by the model."),
}

# --------------------------------------------------------------------------------------------------------------
# Column descriptions (column name -> description); (table, column) overrides take priority
# --------------------------------------------------------------------------------------------------------------
D = {
    "learner_id": "Unique ID of a learner (a person). One learner can be enrolled in more than one pathway.",
    "enrollment_id": "Unique ID of one learner's enrolment in one pathway. This is the unit the model scores.",
    "pathway_id": "ID of the learning pathway: 1 = Data Analyst, 2 = Web Developer, 3 = Python Foundations.",
    "module_id": "ID of a module (22 modules across the 3 pathways).",
    "org_id": "ID of the client organisation the learner belongs to. Blank for individual (non-organisation) learners.",
    "cohort_id": "ID of the client cohort the learner was placed in. Blank for individual learners.",
    "mentor_id": "ID of a mentor (1 to 100).",
    "activity_id": "Unique ID of one learning event.",
    "assessment_id": "Unique ID of one assessment attempt.",
    "progress_id": "Unique ID of one module progress record.",
    "session_id": "Unique ID of one mentor session.",
    # learners
    "signup_date": "Date the learner signed up on the platform.",
    "learner_type": "Type of learner: Student, Professional or Organizational. Spelling and capitalisation standardised.",
    "acquisition_channel": "How the learner arrived (for example Referral, Paid ads, Organization invite). 18 source "
                           "spellings were merged into 7 channels.",
    "prior_experience": "Self-reported coding experience: None, Beginner or Intermediate. Missing values set to 'Unknown'.",
    "country": "Learner's country (10 countries). Short codes such as NG were expanded to full names. Left blank when "
               "missing in the source.",
    "weekly_hours_goal": "Hours per week the learner plans to study (self-reported). Missing values were filled with "
                         "the median.",
    "has_mentor": "True when the learner has a mentor. Only learners with this flag have mentor sessions in the data "
                  "(inferred - confirm with the data owner).",
    "weekly_hours_goal_missing": "True when weekly_hours_goal was missing in the source and was filled with the median.",
    # enrollments
    "enrolled_date": "Date the learner enrolled in the pathway.",
    "status": "Enrolment status in the source system: active, completed or dropped.",
    "completion_date": "Date the pathway was completed. Blank unless status is completed.",
    "last_activity_date": "Last activity date stored by the platform: the learner's FINAL last activity (equal to last_activity "
                          "for every enrolment with activity; equal to the enrolment date if the learner never started). Not "
                          "used as a model input: for earlier snapshot dates it would reveal what happens later.",
    "dropout_flag": "True when status is dropped (identical to status = 'dropped' in this data).",
    # activity
    "activity_type": "Type of learning event: exercise, forum, lesson_view, login or project. Trimmed and lower-cased.",
    "duration_minutes": "Length of the event in minutes. Missing values set to 0 and flagged; values over 240 capped at 240.",
    "ts": "Date and time of the event (UTC; time-zone marker removed). Renamed from activity_date.",
    "duration_missing": "True when the event's duration was missing in the source.",
    # progress
    "started_at": "When the learner started the module (UTC).",
    "completed_at": "When the module was completed (UTC). Blank unless the module status is completed.",
    "time_spent_minutes": "Minutes spent on the module. Values over 1,200 were capped at 1,200.",
    "attempts": "Number of attempts at the module (1 to 3).",
    # assessments
    "attempt_number": "Attempt number for the assessment (1 to 3).",
    "score": "Score achieved on the attempt, from 0 to 100.",
    "passed": "True when the attempt was marked as passed. Not a simple score threshold (see Known issues).",
    "assessed_at": "Date and time of the attempt (UTC).",
    # sessions
    "session_date": "Date and time of the mentor session (UTC).",
    "session_type": "scheduled or ad hoc.",
    "learner_rating": "Rating the learner gave the session (3 to 5). Optional: blank for about 60% of sessions.",
    # mentors
    "mentor_name": "Mentor's name (fictional in this dataset).",
    "specialty": "Mentor's specialty (Python, Web Development, Data Analysis, SQL and BI, Full-stack, Career coaching).",
    "active_learners": "Number of active learners the mentor has, as recorded in the mentor file (about 220 each).",
    # modules / pathways / orgs / cohorts
    "module_name": "Name of the module.",
    "sequence_order": "Position of the module within its pathway (1 = first).",
    "module_type": "lesson, project or assessment.",
    "est_hours": "Estimated hours to complete the module.",
    "difficulty_score": "Difficulty rating of the module on a 1.5 to 7.5 scale (higher = harder; direction inferred).",
    "pathway_name": "Name of the pathway: Data Analyst, Web Developer or Python Foundations.",
    "target_role": "Job role the pathway prepares learners for.",
    "difficulty_level": "Pathway difficulty level (all are Beginner).",
    "est_duration_weeks": "Estimated duration of the pathway in weeks (Data Analyst 16, Web Developer 18, Python Foundations 8).",
    "is_active": "True when the pathway is currently offered.",
    "org_name": "Client organisation name (fictional in this dataset).",
    "industry": "Industry of the client organisation.",
    "contract_start_date": "Contract start date (stored as text, YYYY-MM-DD).",
    "seats_purchased": "Number of learner seats the organisation bought.",
    "onboarding_status": "Client onboarding status: live or in progress.",
    "go_live_date": "Date the client went live (stored as text). Blank while onboarding is still in progress.",
    "cohort_name": "Name of the cohort (city, pathway and start month).",
    "start_date": "Cohort start date (stored as text, YYYY-MM-DD).",
    "end_date": "Cohort end date (stored as text, YYYY-MM-DD).",
    "mentor_ratio": "Mentor ratio of the cohort. Assumed to be learners per mentor; the direction is not documented "
                    "(confirm).",
    # enrollment_base
    "first_activity": "Date and time of the learner's first learning event in this pathway.",
    "last_activity": "Date and time of the learner's last learning event in this pathway, rebuilt from the activity "
                     "records. Blank if the learner never started.",
    "n_activity_events": "Total number of learning events in this pathway (0 if never started).",
    "cohort_start_date": "Start date of the learner's cohort (text). Blank for individual learners.",
    "org_industry": "Industry of the learner's client organisation. Blank for individual learners.",
    "is_org_learner": "True when the learner belongs to a client organisation (org_id present).",
    "never_started": "True when the enrolment has no learning events at all.",
    "n_enrollments_for_learner": "Number of pathways the learner is enrolled in (1 or 2).",
    "multi_pathway_learner": "True when the learner is enrolled in more than one pathway.",
    "est_dropout_date": "For dropped enrolments only: estimated dropout date = last real activity + 21 days (or enrolment "
                        "date + 21 days if the learner never started).",
    "outcome_date": "Date the outcome happened: completion date for completed, est_dropout_date for dropped, blank for "
                    "active.",
    "days_since_last_activity_at_snapshot": "Days from last_activity to 1 Nov 2026. For checks only - not a model input.",
    "days_enrolled_at_snapshot": "Days from enrolment to 1 Nov 2026. For checks only - not a model input.",
    # snapshots / features
    "snapshot_date": "The date the learner was 'photographed'. Weekly Sundays from 22 Mar to 27 Sep 2026 for training, "
                     "plus 1 Nov 2026 for scoring.",
    "dropout_30d": "THE LABEL: 1 if the learner reaches dropout (21 days silent) within the 30 days after snapshot_date, "
                   "otherwise 0. Blank for scoring rows.",
    "is_scoring": "True for the 21,721 learners active on 1 Nov 2026 (no label); False for training rows.",
    "days_enrolled": "Days between enrolled_date and snapshot_date.",
    "events_total": "All learning events before the snapshot date.",
    "active_days_total": "Number of different days with at least one learning event, before the snapshot date.",
    "events_7d": "Learning events in the 7 days before the snapshot.",
    "minutes_7d": "Minutes of learning in the 7 days before the snapshot.",
    "active_days_7d": "Days with activity in the 7 days before the snapshot (0 to 7).",
    "events_14d": "Learning events in the 14 days before the snapshot.",
    "minutes_14d": "Minutes of learning in the 14 days before the snapshot.",
    "active_days_14d": "Days with activity in the 14 days before the snapshot.",
    "events_30d": "Learning events in the 30 days before the snapshot.",
    "minutes_30d": "Minutes of learning in the 30 days before the snapshot.",
    "active_days_30d": "Days with activity in the 30 days before the snapshot.",
    "logins_14d": "Logins in the 14 days before the snapshot.",
    "exercises_14d": "Exercises done in the 14 days before the snapshot.",
    "forum_14d": "Forum posts in the 14 days before the snapshot.",
    "events_prev7d": "Learning events in the week before the last week (days 8 to 14 before the snapshot).",
    "minutes_prev7d": "Minutes of learning in days 8 to 14 before the snapshot.",
    "modules_started": "Modules started before the snapshot.",
    "modules_completed": "Modules completed before the snapshot.",
    "minutes_on_completed": "Total minutes spent on modules completed before the snapshot.",
    "avg_attempts_completed": "Average attempts across completed modules. Blank if none completed.",
    "n_assessments": "Assessment attempts before the snapshot.",
    "avg_score": "Average assessment score before the snapshot. Blank if no assessments yet.",
    "min_score": "Lowest assessment score before the snapshot. Blank if no assessments yet.",
    "last_score": "Most recent assessment score before the snapshot. Blank if no assessments yet.",
    "n_failed": "Assessment attempts marked as not passed before the snapshot.",
    "n_sessions": "Mentor sessions before the snapshot.",
    "avg_rating": "Average rating the learner gave mentor sessions. Blank if none rated.",
    "sessions_30d": "Mentor sessions in the 30 days before the snapshot.",
    "days_since_last_activity": "Days between the last learning event and the snapshot date ('days silent'). If the "
                               "learner never started, days since enrolment.",
    "no_activity_yet": "True when the learner has no learning events before the snapshot.",
    "days_since_last_module_start": "Days since a module was last started. Blank if none started.",
    "days_since_last_module_complete": "Days since a module was last completed. Blank if none completed.",
    "days_since_last_assessment": "Days since the last assessment attempt. Blank if none.",
    "days_since_last_session": "Days since the last mentor session. Blank if none.",
    "events_trend_7d": "events_7d minus events_prev7d. Negative = activity falling.",
    "minutes_trend_7d": "minutes_7d minus minutes_prev7d. Negative = study time falling.",
    "pct_pathway_completed": "modules_completed divided by the number of modules in the pathway (0 to 1).",
    "modules_per_week": "modules_completed divided by weeks enrolled (at least 1 week).",
    "goal_attainment_7d": "Minutes studied in the last 7 days divided by the weekly hours goal in minutes (1 = goal met).",
    "organisation": "Name of the learner's client organisation (fictional). Blank for individual learners.",
    "cohort": "Name of the learner's client cohort. Blank for individual learners.",
    "last_mentor": "Name and number of the mentor of the learner's most recent session. Blank if none. Mentor names repeat, so the number identifies the person. Not an assignment.",
    "proj_submissions": "Project submissions in this pathway before the snapshot date.",
    "proj_resubmissions": "Project submissions beyond the first for the same module (a resubmission follows a revision request).",
    "days_since_last_project": "Days since the last project submission in this pathway. Blank if none yet.",
    "project_id": "Unique ID of one project submission.",
    "review_status": "Review outcome: approved, revision requested or pending. Not a model input.",
    "rubric_score": "Reviewer's rubric score, 35 to 96. Blank for submissions not yet scored. Not a model input.",
    "n_modules_in_pathway": "Number of modules in the pathway (Data Analyst 8, Web Developer 8, Python Foundations 6).",
    "split": "Which part of the data the learner is in: train (70%), valid (15%) or test (15%), chosen at random by "
             "learner with seed 42.",
    # model outputs
    "rank": "Position in the list, 1 = highest risk.",
    "risk_score": "Model's estimated probability (0 to 1) that the learner reaches dropout within 30 days. Use as a "
                  "ranking; see Known issues on calibration for today's learners.",
    "tier": "Priority = top 10% by risk score, Watch = next 10%, Standard = the rest.",
    "risk_tier": "Priority = top 10% by risk score (about 22 per mentor per week with 100 mentors), Watch = next 10%, "
                 "Standard = the rest.",
    "reason_1": "Strongest reason the model gives for this learner's risk, in plain English.",
    "reason_2": "Second reason (from a different area than reason 1).",
    "reason_3": "Third reason (from a different area than reasons 1 and 2).",
    "suggested_action": "Suggested next step from simple rules (silence length, last assessment score, mentor contact). "
                        "For mentors to judge; rules need Business Analyst sign-off.",
    "last_mentor_id": "Mentor of the learner's most recent session. NOT an assignment. Blank if the learner has had no "
                      "session.",
    "confidence": "Confirmed = Priority on both 25 Oct and 1 Nov; Likely = high risk (Priority or Watch) on both dates; "
                  "Check first = risk rose only in the last week; Not flagged = Standard on 1 Nov.",
    "main_driver_area": "Area of the learner's top reason: Recent activity, Progress, Assessments, Mentor contact or "
                        "Profile and history. Blank if no reason is shown.",
    "score_oct25": "Risk score for the same learner using data up to 25 Oct 2026 (a week earlier).",
    "tier_oct25": "Tier on 25 Oct 2026 (using that date's ranking).",
    "rank_nov1": "Rank on 1 Nov 2026.", "score_nov1": "Risk score on 1 Nov 2026.", "tier_nov1": "Tier on 1 Nov 2026.",
    "rank_oct25": "Rank on 25 Oct 2026.",
}
OV = {
    ("activity", "pathway_id"): "Pathway of the module the event belongs to. Added by the pipeline because activity has "
                                "no enrollment_id.",
    ("progress", "status"): "Module status: in_progress, completed or abandoned.",
    ("sessions", "duration_minutes"): "Session length in minutes (25, 30, 40, 45 or 60).",
    ("assessments", "module_id"): "Module the assessment belongs to.",
    ("at_risk_ranked", "days_since_last_activity"): "Days since the learner's last learning event at 1 Nov 2026.",
    ("at_risk_app_list", "days_since_last_activity"): "Days since the learner's last learning event at 1 Nov 2026 "
                                                      "('days silent').",
    ("at_risk_ranked", "reason_1"): "One of the top 3 reasons (may repeat an idea in reason 2 or 3; replaced by "
                                    "distinct reasons in at_risk_app_list).",
    ("at_risk_ranked", "reason_2"): "Second of the top 3 reasons (may overlap reason 1).",
    ("at_risk_ranked", "reason_3"): "Third of the top 3 reasons (may overlap reasons 1 and 2).",
    ("projects", "ts"): "Date and time the project was submitted (UTC). Renamed from submitted_at.",
    ("projects", "pathway_id"): "Pathway of the project's module. Added by the pipeline.",
    ("enrollment_base", "est_duration_weeks"): "Estimated duration of the pathway in weeks.",
    ("enrollment_base", "mentor_ratio"): "Mentor ratio of the learner's cohort (blank for individual learners).",
    ("features_30d", "mentor_ratio"): "Mentor ratio of the learner's cohort (blank for individual learners).",
    ("features_30d", "org_industry"): "Industry of the learner's client organisation (blank for individual learners).",
}
CLEAN_NOTES = {
    ("learners", "acquisition_channel"): "18 spellings merged into 7 (Cleaning log C1).",
    ("learners", "learner_type"): "Case standardised (Cleaning log C2).",
    ("learners", "country"): "Codes expanded to names (Cleaning log C3); about 3% blank.",
    ("learners", "prior_experience"): "Missing set to 'Unknown' (C4).",
    ("learners", "weekly_hours_goal"): "Missing filled with the median (C5).",
    ("activity", "duration_minutes"): "Missing set to 0 and flagged; capped at 240 (C7, C8).",
    ("progress", "time_spent_minutes"): "Capped at 1,200 (C9).",
}

SOURCE_COLS = set()  # filled at run time from the cleaned source tables


def friendly_type(s):
    t = str(s.dtype)
    if t.startswith("int"):
        return "whole number"
    if t.startswith("float"):
        return "decimal number"
    if t.startswith("bool"):
        return "true/false"
    if t.startswith("datetime"):
        return "date and time"
    return "text"


def _num(v):
    """Readable number: whole numbers with thousands separators, no scientific notation."""
    if float(v).is_integer():
        return f"{int(v):,}"
    return f"{v:,.0f}" if abs(v) >= 1000 else f"{v:.4g}"


def observed(s, nrows):
    nn = s.dropna()
    if nn.empty:
        return "all blank"
    t = str(s.dtype)
    if t.startswith("bool"):
        return f"{nn.mean():.0%} true"
    if t.startswith("datetime"):
        return f"{nn.min():%d %b %Y} to {nn.max():%d %b %Y}"
    if t.startswith(("int", "float")):
        if nn.nunique() == nrows and t.startswith("int"):
            return "unique per row"
        if nn.nunique() <= 8 and (nn % 1 == 0).all():
            return ", ".join(_num(v) for v in sorted(nn.unique()))
        return f"{_num(nn.min())} to {_num(nn.max())}"
    u = nn.nunique()
    if u == nrows:
        return "unique per row"
    if u <= 12:
        return "; ".join(sorted(map(str, nn.unique())))[:160]
    return f"{u:,} distinct values"


CREATED_IN_CLEANING = {("activity", "pathway_id"), ("activity", "duration_missing"),
                       ("learners", "weekly_hours_goal_missing"), ("projects", "pathway_id")}
CLEANED_FIELDS = set(CLEAN_NOTES) | {("activity", "ts"), ("projects", "ts")}


LOOKUPS = {("at_risk_app_list", "organisation"), ("at_risk_app_list", "cohort"), ("at_risk_app_list", "last_mentor")}


def basis_for(table, col):
    layer = TABLES[table][1]
    script = TABLES[table][3]
    if (table, col) in LOOKUPS:
        return f"Looked up from a source table (script {script.split('_')[0]})"
    if layer == SRC:
        if (table, col) in CREATED_IN_CLEANING:
            return f"Created by pipeline (script {script.split('_')[0]})"
        if (table, col) in CLEANED_FIELDS:
            return "Source field, cleaned"
        return "Source field (meaning inferred from name and values)"
    if col in SOURCE_COLS and (table, col) not in OV:
        return "Carried over from a source table"
    return ("Model output" if layer == OUT else "Created by pipeline") + f" (script {script.split('_')[0]})"


# --------------------------------------------------------------------------------------------------------------
def style_sheet(ws, widths, header_row=1, wrap_cols=None, freeze="A2", filter_ref=True):
    thin = Side(style="thin", color="D9D9D9")
    for c in ws[header_row]:
        c.font = Font(name=FONT, bold=True, color="FFFFFF", size=10)
        c.fill = PatternFill("solid", fgColor="1F3864")
        c.alignment = Alignment(wrap_text=True, vertical="center")
    for row in ws.iter_rows(min_row=header_row + 1):
        for c in row:
            c.font = Font(name=FONT, size=10)
            c.alignment = Alignment(wrap_text=True, vertical="top")
            c.border = Border(bottom=thin)
    for i, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = w
    ws.freeze_panes = freeze
    if filter_ref:
        ws.auto_filter.ref = f"A{header_row}:{get_column_letter(ws.max_column)}{ws.max_row}"
    ws.sheet_view.zoomScale = 100


def main(proc, model, raw, out):
    proc, model, out = Path(proc), Path(model), Path(out)
    dfs = {}
    for name, (fname, *_rest) in TABLES.items():
        p = proc / fname
        if not p.exists():
            print(f"skipped (file not found): {p}")
            continue
        dfs[name] = pd.read_csv(p) if fname.endswith(".csv") else pd.read_parquet(p)
    for name, (_f, layer, *_r) in TABLES.items():
        if layer == SRC and name in dfs:
            SOURCE_COLS.update(dfs[name].columns)
    feats = set()
    mp = model / "lgbm_30d_meta.json"
    if mp.exists():
        feats = set(json.load(open(mp))["features"])
    dq = json.load(open(proc / "dq_report.json")) if (proc / "dq_report.json").exists() else {}

    eb, L, A = dfs["enrollment_base"], dfs["learners"], dfs["assessments"]

    # ---------------- numbers quoted in the issues (calculated now) ----------------
    gap = eb.days_since_last_activity_at_snapshot
    n_active_long = int(((eb.status == "active") & (gap >= 21)).sum())
    n_active = int((eb.status == "active").sum())
    n_drop_recent = int(((eb.status == "dropped") & (gap < 21)).sum())
    n_drop = int((eb.status == "dropped").sum())
    has_la = eb.last_activity.notna()
    n_la_mismatch = int(((eb.last_activity_date.dt.normalize() - eb.last_activity.dt.normalize()).abs().dt.days > 1)[has_la].sum())
    n_la_match = int(has_la.sum()) - n_la_mismatch
    n_multi = int(eb[eb.multi_pathway_learner].learner_id.nunique())
    ns = eb[eb.never_started]
    ns_drop, ns_act = int((ns.status == "dropped").sum()), int((ns.status == "active").sum())
    pmin, fmax = float(A[A.passed].score.min()), float(A[~A.passed].score.max())
    n_country_blank = int(L.country.isna().sum())
    n_goal_missing = int(L.weekly_hours_goal_missing.sum())
    n_unknown_exp = int((L.prior_experience == "Unknown").sum())
    n_org_blank = int(L.org_id.isna().sum())
    act, prog, ses = dfs["activity"], dfs["progress"], dfs["sessions"]
    wk = {}
    for start in ["2026-10-11", "2026-10-18", "2026-10-25"]:
        s = pd.Timestamp(start)
        e = s + pd.Timedelta(days=7)
        wk[start] = (int(((act.ts >= s) & (act.ts < e)).sum()), int(((prog.completed_at >= s) & (prog.completed_at < e)).sum()),
                     int(((ses.session_date >= s) & (ses.session_date < e)).sum()))
    a, b, c = wk["2026-10-11"], wk["2026-10-18"], wk["2026-10-25"]
    pct = lambda new, old: f"{(new / old - 1):+.0%}"
    mentors_sum = int(dfs["mentors"].active_learners.sum())
    comp = dfs.get("at_risk_compare")
    nan = float("nan")
    rp = model / "final_test_report.json"
    rep_ = json.load(open(rp)) if rp.exists() else {}
    prec = rep_.get("precision at top 10%", nan)
    rec = rep_.get("recall at top 10%", nan)
    app = dfs.get("at_risk_app_list")
    n_priority = int((app.risk_tier == "Priority").sum()) if app is not None else 0
    mean_score = float(app.risk_score.mean()) if app is not None else nan
    snp = dfs.get("snapshots_30d")
    hist_rate = float(snp[~snp.is_scoring].dropout_30d.astype(float).mean()) if snp is not None else nan
    fp, cp = model / "fairness_by_group.csv", model / "calibration_by_decile.csv"
    org_recall = ind_recall = org_rate = ind_rate = calib_gap = nan
    if fp.exists():
        fr = pd.read_csv(fp)
        o = fr[(fr.group == "is_org_learner") & (fr.level == "Organisation")].iloc[0]
        i_ = fr[(fr.group == "is_org_learner") & (fr.level == "Individual")].iloc[0]
        org_recall, ind_recall, org_rate, ind_rate = o["recall"], i_["recall"], o["actual rate"], i_["actual rate"]
        calib_gap = float((fr["predicted rate"] - fr["actual rate"]).abs().max())
    if cp.exists():
        cc = pd.read_csv(cp)
        calib_gap = max(calib_gap if calib_gap == calib_gap else 0.0, float((cc.predicted - cc.actual).abs().max()))

    wb = Workbook()

    # ================= Definitions =================
    wsD = wb.active
    wsD.title = "Definitions"
    wsD.append(["Term", "Definition", "Where it is used", "Status", "Needs sign-off from"])
    defs = [
        ("Enrolment (learner-pathway)", "One learner enrolled in one pathway. A learner in two pathways has two enrolments. "
         "All counts and scores in this project are per enrolment.", "enrollment_base, features_30d, all lists", "Project decision", "-"),
        ("Active learner", f"An enrolment whose source status is 'active' on the data snapshot date (1 Nov 2026): {n_active:,} "
         "enrolments. Includes learners whose activity has slowed but who are not yet labelled dropped (dataset README).",
         "Scoring population", "Source definition", "-"),
        ("Completed", "Source status 'completed': the learner finished the pathway and has a completion date.", "enrollments", "Source definition", "-"),
        ("Dropout (source label)", f"Source status 'dropped' (dropout_flag = True): {n_drop:,} enrolments. The dataset README defines "
         "it as no activity for 21 or more days before the snapshot while the pathway is incomplete.", "enrollments", "Source definition - agrees with the 21-day rule for every dropped enrolment (K3)", "Data Analyst, Business Analyst"),
        ("Dropout (modelling definition)", "A learner 'reaches dropout' on the date of their last real activity plus 21 days (est_dropout_date). "
         "The model predicts whether this date falls within the next 30 days. It agrees with the source 'dropped' status for every dropped enrolment.", "snapshots_30d.dropout_30d", "Working definition - pending sign-off", "Data Analyst, Business Analyst"),
        ("Prediction window", "30 days after the snapshot date. A 14-day window has not been tested yet.", "dropout_30d", "Working definition - pending sign-off", "Business Analyst"),
        ("Snapshot (as-of date)", "A date on which each learner who is still in play is 'photographed'. Weekly Sundays from 22 Mar to 27 Sep 2026 "
         "train the model; 1 Nov 2026 is used for scoring. Inputs use only records dated before the snapshot.", "snapshots_30d, features_30d", "Project decision", "-"),
        ("Days silent", "Days between a learner's last learning event and the snapshot date (days_since_last_activity). If the learner has never "
         "started, days since enrolment.", "Features, lists, app", "Project decision", "-"),
        ("Risk score", "The model's estimated probability (0 to 1) of reaching dropout within 30 days. Best read as a ranking.", "at_risk_* tables, app", "Model output", "-"),
        ("Priority / Watch / Standard tier", f"Learners ranked by risk score: Priority = top 10% ({n_priority:,} learners, about 22 per mentor per week with 100 "
         "mentors), Watch = next 10%, Standard = the rest. The 10% reflects mentor capacity.", "at_risk_* tables, app", "Agreed with the project lead (capacity of 22 per mentor per week)", "Business Analyst (confirm capacity)"),
        ("Confidence label", "Confirmed = Priority on both 25 Oct and 1 Nov. Likely = Priority or Watch on both dates. Check first = high risk on 1 Nov "
         "but Standard on 25 Oct (risk rose only in the last week). Not flagged = Standard on 1 Nov.", "at_risk_compare, at_risk_app_list", "Project decision - see Known issues K1", "Business Analyst"),
        ("Main driver area", "The area of the learner's top reason: Recent activity, Progress, Assessments, Mentor contact or Profile and history.", "at_risk_app_list", "Model output", "-"),
        ("Suggested action", "A next step chosen by simple rules from silence length, last assessment score and mentor contact. A starting point for mentors.", "at_risk_* tables, app", "Draft rules", "Business Analyst, mentors"),
        ("Never started", f"An enrolment with no learning events at all ({int(eb.never_started.sum()):,} enrolments: {ns_drop:,} dropped and {ns_act:,} still active).", "enrollment_base", "Project decision", "-"),
        ("Multi-pathway learner", f"A learner enrolled in more than one pathway ({n_multi:,} learners).", "enrollment_base", "Project decision", "-"),
        ("Individual vs organisation learner", "Organisation learners have an org_id (they belong to a client). Individual learners have none.", "is_org_learner", "Project decision", "-"),
        ("Mentored learner", "has_mentor = True in the learner file. Only these learners have mentor sessions in the data.", "learners", "Inferred", "Data owner"),
        ("Learner-level split", "Each learner is placed in exactly one of train (70%), valid (15%) or test (15%), so the model is never tested on a person it has seen.", "learner_split", "Modelling method", "-"),
        ("Precision / recall at the Priority cut", f"On held-out test learners: of the learners flagged Priority, about {prec:.0%} really reach dropout (precision); the Priority cut catches about {rec:.0%} of all dropouts (recall).",
         "final_test_report.json, app", "Model result", "-"),
    ]
    for r in defs:
        wsD.append(list(r))
    style_sheet(wsD, [30, 85, 30, 38, 28])

    # ================= Tables =================
    wsT = wb.create_sheet("Tables")
    wsT.append(["Table", "File", "Layer", "One row per", "Rows", "Columns", "Built by", "Key", "Notes"])
    for name, (fname, layer, grain, script, key, notes) in TABLES.items():
        if name not in dfs:
            continue
        wsT.append([name, fname, layer, grain, len(dfs[name]), dfs[name].shape[1], script, key, notes])
    for name, (grain_txt, note_txt) in NOT_LOADED.items():
        n = None
        if raw and (Path(raw) / f"{name}.json").exists():
            with open(Path(raw) / f"{name}.json", encoding="utf-8") as fh:
                n = max(sum(1 for _ in fh) - 2, 0)
        wsT.append([name, f"{name}.json", "Source not loaded", grain_txt, n, None, "-", "-", note_txt])
    style_sheet(wsT, [20, 28, 20, 44, 12, 10, 30, 28, 70])
    for r in range(2, wsT.max_row + 1):
        for col in (5, 6):
            wsT.cell(r, col).number_format = "#,##0"

    # ================= Columns =================
    wsC = wb.create_sheet("Columns")
    wsC.append(["Table", "Column", "Type", "Description", "Basis", "Missing %", "Observed values / range", "Model input?", "Notes"])
    for name in TABLES:
        if name not in dfs:
            continue
        df = dfs[name]
        for col in df.columns:
            desc = OV.get((name, col)) or D.get(col) or "(description to be added)"
            note = CLEAN_NOTES.get((name, col), "")
            if name == "enrollment_base" and col in ("est_dropout_date", "outcome_date"):
                note = "Used only to build the label; not a model input."
            model_in = "Yes" if (name == "features_30d" and col in feats) else ("No" if name in ("features_30d", "snapshots_30d") else "")
            wsC.append([name, col, friendly_type(df[col]), desc, basis_for(name, col),
                        float(df[col].isna().mean()), observed(df[col], len(df)), model_in, note])
    style_sheet(wsC, [18, 34, 14, 78, 34, 10, 44, 10, 36])
    for r in range(2, wsC.max_row + 1):
        wsC.cell(r, 6).number_format = "0.0%"
    missing_desc = [(r[0].value, r[1].value) for r in wsC.iter_rows(min_row=2) if r[3].value == "(description to be added)"]

    # ================= Cleaning log =================
    wsL = wb.create_sheet("Cleaning log")
    wsL.append(["ID", "Table", "Rule applied", "Values or rows affected", "Why", "Script"])
    dup = dq.get("activity_duplicates_dropped")
    cap_a = dq.get("activity_duration_capped")
    cap_p = dq.get("progress_time_spent_capped")
    med = float(L.weekly_hours_goal.median())
    n_dur_missing = int(act.duration_missing.sum())
    log = [
        ("C1", "learners", "Merged 18 spellings of acquisition channel into 7 (for example google = Organic search, friend = Referral).",
         f"{dq.get('learners_channel_levels', 7)} channels remain; mapping of 'google', 'instagram' etc. is an assumption", "Stops one channel appearing as several.", "01_ingest_clean.py"),
        ("C2", "learners", "Standardised learner_type capitalisation and spacing.", "All rows", "Student and student must count as one group.", "01_ingest_clean.py"),
        ("C3", "learners", "Expanded country codes (for example NG = Nigeria, UK = United Kingdom) and standardised capitalisation.", "Rows with short codes or odd case", "Correct country totals and filters.", "01_ingest_clean.py"),
        ("C4", "learners", "Set missing prior_experience to 'Unknown'.", f"{n_unknown_exp:,} learners", "Keeps these learners as their own group.", "01_ingest_clean.py"),
        ("C5", "learners", f"Filled missing weekly_hours_goal with the median ({med:g} hours) and kept weekly_hours_goal_missing = True.", f"{n_goal_missing:,} learners", "Keeps rows without hiding that the value was missing.", "01_ingest_clean.py"),
        ("C6", "learners", "Dropped full_name and email.", "All rows", "Personal data the model does not need.", "01_ingest_clean.py"),
        ("C7", "activity", "Set missing duration_minutes to 0 and kept duration_missing = True.", f"{n_dur_missing:,} events", "Keeps the event without inventing a duration.", "01_ingest_clean.py"),
        ("C8", "activity", "Capped duration_minutes at 240.", f"{cap_a:,} events" if cap_a is not None else "see dq_report.json", "Limits extreme values without deleting the learner's activity.", "01_ingest_clean.py"),
        ("C9", "progress", "Capped time_spent_minutes at 1,200.", f"{cap_p:,} records" if cap_p is not None else "see dq_report.json", "Same reason as C8.", "01_ingest_clean.py"),
        ("C10", "activity", "Removed duplicate events (same learner, time, type and module).", f"{dup:,} events removed" if dup is not None else "see dq_report.json", "Double-counted events inflate activity.", "01_ingest_clean.py"),
        ("C11", "activity", "Removed events dated after the snapshot date.", f"{dq.get('activity_after_snapshot_dropped', 0):,} events", "Nothing from the future may be used.", "01_ingest_clean.py"),
        ("C12", "activity", "Added pathway_id by joining each event's module to its pathway.", "All events", "Activity has no enrollment_id; this keeps activity from one pathway from being credited to another for learners in two pathways.", "01_ingest_clean.py"),
        ("C13", "all tables", "Parsed dates and times; removed time-zone markers (all times are UTC).", "All date columns", "Consistent types for time-based work.", "01_ingest_clean.py"),
        ("C14", "enrollment_base", "Rebuilt last_activity from the activity records, per learner and pathway.", f"{int(has_la.sum()):,} enrolments with activity; matches the stored last_activity_date for {n_la_match:,}", "Needed to calculate days silent before each snapshot date and the estimated dropout date (K4).", "02_build_enrollment_table.py"),
    ]
    for r in log:
        wsL.append(list(r))
    style_sheet(wsL, [7, 18, 80, 40, 58, 30])

    # ================= Known issues =================
    wsK = wb.create_sheet("Known issues")
    wsK.append(["ID", "Issue", "Evidence", "Impact", "Handled so far", "Owner / next step"])
    issues = [
        ("K1", "The final week of data (25 to 31 Oct 2026) is much thinner than earlier weeks. It is not known whether the week is incomplete or a real slump.",
         f"Learning events: {a[0]:,} / {b[0]:,} / {c[0]:,} in the weeks starting 11, 18 and 25 Oct ({pct(c[0], b[0])} in the last week). "
         f"Modules completed: {a[1]:,} / {b[1]:,} / {c[1]:,} ({pct(c[1], b[1])}). Mentor sessions: {a[2]:,} / {b[2]:,} / {c[2]:,} ({pct(c[2], b[2])}).",
         f"Many learners look recently silent on 1 Nov, so risk scores are higher than usual (mean {mean_score:.2f} against {hist_rate:.2f} historically). Counts of 'dropouts' and Power BI trends for late October may also be affected.",
         "Scores re-computed as of 25 Oct and compared; learners whose risk rose only in the last week are labelled 'Check first'.",
         "Data owner: confirm whether 25 to 31 Oct is complete. Data Analyst: check dashboards for the same dip."),
        ("K2", "The dropout definition (21 days silent, 30-day prediction window) has not been signed off by the other roles.", f"Working definition from the dataset README. The source 'dropped' status agrees with it for all {n_drop:,} dropped enrolments (K3).",
         "The label, the Data Analyst's drop-off report and the Business Analyst's rules catalogue could disagree.", "Used as the working definition everywhere.", "Data Analyst and Business Analyst: confirm or change. A change means rebuilding the label and model."),
        ("K3", "Some active enrolments are already past the 21-day dropout rule.",
         f"{n_active_long:,} of {n_active:,} active enrolments are 21+ days silent on 1 Nov (the dataset README says 'active' includes learners whose activity has slowed). "
         f"All {n_drop:,} dropped enrolments are at least 21 days silent, so the source status and the 21-day rule agree.",
         "These learners are about to be labelled dropped; reports that count 'dropouts' from the status field will lag the 21-day rule slightly.",
         "The model ranks them at the top of the list (they are the 'almost gone' group).", "Data Analyst: decide whether reports treat them as dropped."),
        ("K4", "The stored last_activity_date is the final value, so it cannot be used as a model input.",
         f"It equals the real last activity for all {n_la_match:,} enrolments with activity, so it is accurate. But for an earlier snapshot date it would reveal what happens later.",
         "Using it as an input would leak the outcome and make the model look better than it is.", "Not used; days silent is rebuilt from activity records dated before each snapshot.", "-"),
        ("K5", "Activity records have no enrollment_id.", f"{n_multi:,} learners are enrolled in two pathways.",
         "Activity must be matched to a pathway through the module.", "Done in cleaning step C12.", "None, unless the source adds enrollment_id."),
        ("K6", "The 'passed' flag is not a simple score threshold.", f"Lowest passing score is {pmin:g} but the highest failing score is {fmax:g}.",
         "Pass rates cannot be recomputed from scores alone.", "The flag is used as supplied; scores are used separately.", "Data owner: confirm how pass marks are set (per module?)."),
        ("K7", "Missing values in learner and session fields.", f"country blank for {n_country_blank:,} learners; weekly_hours_goal missing for {n_goal_missing:,}; prior_experience 'Unknown' for {n_unknown_exp:,}; learner_rating blank for about 60% of sessions.",
         "Small groups are less certain; country-level results should be read with care.", "Kept visible (flags and 'Unknown'), not guessed.", "Data owner: can these be completed?"),
        ("K8", "Organisation and cohort IDs are blank for individual learners.", f"{n_org_blank:,} learners have no org_id.", "Organisation views exclude individual learners.", "is_org_learner flag created.", "-"),
        ("K9", "Learners are not assigned to mentors in the data.", f"Only learners with has_mentor = True have sessions. last_mentor_id is the mentor of the last session, not an assignment. Mentor file lists {mentors_sum:,} active learners in total.",
         "Weekly lists cannot yet be routed to the right mentor.", "last_mentor_id supplied where available.", "Business Analyst: agree an assignment rule (for example by pathway and specialty)."),
        ("K10", "mentor_ratio has no documented direction.", "Values 8, 10, 12, 15, 20, 25.", "Cannot say whether 12 means 12 learners per mentor.", "Not used as a driver in reasons.", "Data owner: confirm."),
        ("K11", "Risk scores are validated as a ranking and as probabilities on historical test learners, not on 1 Nov learners.",
         f"On held-out test learners predicted and actual risk match within about {calib_gap:.2f} in every group and risk decile.", "A score of 0.4 is reliable historically; today's mean score is inflated by K1.", "Ranking validated on later weeks it never saw.", "Do not quote 'X% will drop out' from today's scores until K1 is resolved."),
        ("K12", "With one global Priority cut-off, organisation learners are flagged less often.", f"Recall {org_recall:.2f} for organisation learners against {ind_recall:.2f} for individuals; they also drop out less ({org_rate:.0%} against {ind_rate:.0%}).",
         "Client dashboards would show fewer flagged learners than individual learners get.", "Reported in the fairness check.", "Business Analyst: decide whether clients need their own lists or a lower cut-off."),
        ("K13", "The data holds no gender, age or disability fields.", "Checked against the learner file.", "Fairness checks cover pathway, type, country, experience, channel, organisation and mentor only.", "-", "Business Analyst: say if other groups matter."),
        ("K14", "All data is simulated.", "Dataset README. Names, emails and organisations are fictional.", "Results show the method works, not how real learners behave. Real data would need access control and privacy sign-off before any hosted use.", "Stated in the app and README.", "Project lead and data owner before any real-data use."),
        ("K15", "Client onboarding data is not used by the model.",
         "Tested in step 13a: dropout is flat across the quartiles of a client's onboarding delay (10.0% to 11.0%), and every client with learners was already live.",
         "No signal to add. Late client onboarding did not hurt learner retention in this data.",
         "Tested and left out. Project-submission inputs (days since last project, submissions, resubmissions) were adopted in version 1.1 after lifting test PR-AUC from 0.714 to 0.726.", "None."),
        ("K16", "Project review fields (rubric score, revision requests) are not used by the model.",
         "Adding them to project activity gave no further gain in step 13a (validation PR-AUC 0.7379 against 0.7386).",
         "Avoids a small leakage risk: a review may not be known on the day the project is submitted.", "Left out of the model.", "Data owner: say when reviews are recorded, if they should be used later."),
    ]
    for r in issues:
        wsK.append(list(r))
    style_sheet(wsK, [6, 50, 70, 55, 42, 48])

    # ================= README (first sheet) =================
    ws = wb.create_sheet("README", 0)
    ws.sheet_view.showGridLines = False
    ws["A1"] = "Code Klyro Master - Data Dictionary"
    ws["A1"].font = Font(name=FONT, bold=True, size=16, color="1F3864")
    lines = [
        ("Purpose", "Explains every table and column used by the learner retention work, the agreed definitions, how the data was cleaned and what is still open. "
                    "Written for the Data Analyst, Business Analyst and Project Manager so everyone builds on the same meanings."),
        ("Data as of", "Snapshot date 1 Nov 2026 (UTC). The data is simulated (dataset README); names, emails and organisations are fictional."),
        ("Built from", "The files in data/processed and model, by 12a_build_data_dictionary.py. Counts and ranges in this workbook are calculated from those files when it is built."),
        ("Source fields", "No source data dictionary was supplied. Descriptions of source fields are inferred from column names and values and are marked 'Source field (meaning inferred...)' in the Basis column. "
                          "Please confirm them with the data owner."),
        ("Prepared by", "Data Scientist workstream"),
    ]
    r = 3
    for k, v in lines:
        ws.cell(r, 1, k).font = Font(name=FONT, bold=True, size=10)
        c = ws.cell(r, 2, v)
        c.font = Font(name=FONT, size=10)
        c.alignment = Alignment(wrap_text=True, vertical="top")
        ws.cell(r, 1).alignment = Alignment(vertical="top")
        r += 1
    r += 1
    ws.cell(r, 1, "Sheet guide").font = Font(name=FONT, bold=True, size=12, color="1F3864")
    r += 1
    guide = [("Definitions", "Business terms (dropout, active learner, tiers, confidence labels) with their status and who must sign off.", "=COUNTA(Definitions!A:A)-1", "terms"),
             ("Tables", "Every table and file: what one row is, size, script that builds it, key.", "=COUNTA(Tables!A:A)-1", "tables and files"),
             ("Columns", "Every column: type, description, basis, missing %, observed values, model input or not.", "=COUNTA(Columns!B:B)-1", "columns"),
             ("Cleaning log", "Every cleaning rule applied and how many values or rows it touched.", "=COUNTA('Cleaning log'!A:A)-1", "rules"),
             ("Known issues", "Open questions and limits, with evidence, impact and who should act.", "=COUNTA('Known issues'!A:A)-1", "issues")]
    for name, desc, f, unit in guide:
        ws.cell(r, 1, name).font = Font(name=FONT, bold=True, size=10, color="0563C1", underline="single")
        ws.cell(r, 1).hyperlink = f"#'{name}'!A1"
        d = ws.cell(r, 2, desc)
        d.font = Font(name=FONT, size=10)
        d.alignment = Alignment(wrap_text=True, vertical="top")
        n = ws.cell(r, 3, f)
        n.font = Font(name=FONT, size=10)
        n.number_format = "#,##0"
        ws.cell(r, 4, unit).font = Font(name=FONT, size=10)
        r += 1
    r += 1
    ws.cell(r, 1, "How to read the 'Basis' column").font = Font(name=FONT, bold=True, size=12, color="1F3864")
    r += 1
    legend = [("Source field (meaning inferred from name and values)", "Comes straight from the platform data. Meaning guessed from the name and values - confirm."),
              ("Source field, cleaned", "From the platform data, changed by a cleaning rule (see Cleaning log)."),
              ("Carried over from a source table", "A source column copied into a derived table without change."),
              ("Looked up from a source table (script number)", "A name or label copied from a reference table (organisation, cohort, mentor) by joining on its ID."),
              ("Created by pipeline (script number)", "Calculated by our scripts; the formula is in the description and in the code."),
              ("Model output (script number)", "Produced by the model or by rules applied to model output.")]
    for k, v in legend:
        ws.cell(r, 1, k).font = Font(name=FONT, size=10)
        ws.cell(r, 1).alignment = Alignment(wrap_text=True, vertical="top")
        c = ws.cell(r, 2, v)
        c.font = Font(name=FONT, size=10)
        c.alignment = Alignment(wrap_text=True, vertical="top")
        r += 1
    ws.column_dimensions["A"].width = 44
    ws.column_dimensions["B"].width = 100
    ws.column_dimensions["C"].width = 10
    ws.column_dimensions["D"].width = 18

    for sh in wb.worksheets:                      # print setup: landscape, one page wide
        sh.page_setup.orientation = "landscape"
        sh.page_setup.fitToWidth = 1
        sh.page_setup.fitToHeight = 0
        sh.sheet_properties.pageSetUpPr = PageSetupProperties(fitToPage=True)
        if sh.title != "README":
            sh.print_title_rows = "1:1"
    out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out)
    print("saved:", out.resolve())
    print(f"tables documented: {len([n for n in TABLES if n in dfs])} | columns documented: {wsC.max_row - 1} | "
          f"definitions: {wsD.max_row - 1} | cleaning rules: {wsL.max_row - 1} | known issues: {wsK.max_row - 1}")
    if missing_desc:
        print("columns still missing a description:", missing_desc)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--proc", default="data/processed")
    ap.add_argument("--model", default="model")
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="docs/Code_Klyro_Data_Dictionary.xlsx")
    x = ap.parse_args()
    main(x.proc, x.model, x.raw, x.out)
