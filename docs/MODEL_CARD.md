# Model card: Learner Dropout Risk Model

**Project:** Code Klyro Master - Learner Retention Engine (Data Scientist workstream)
**Version:** 1.1 (2 December 2026) | **Data as of:** 1 November 2026 (UTC) | **Data:** simulated
**Model file:** `model/lgbm_30d_final.txt` (with `model/lgbm_30d_meta.json`) | **App:** `app/app.py`
**Owner / contact:** Adedamola Akano | akanoadedamola@gmail.com

## 1. In one paragraph

The model estimates, for each active learner on each pathway, how likely they are to reach **dropout within the next
30 days**, where dropout means 21 or more days with no learning activity while the pathway is incomplete. Each week it
ranks all active learners, and the top 10% (the **Priority** tier, about 22 learners per mentor with 100 mentors) go to
mentors for follow-up, with plain-English reasons and a confidence label. It supports human decisions. It does not make
decisions about learners.

## 2. Intended use

| | |
|---|---|
| **Intended use** | A weekly ranked list so mentors can contact learners who look likely to disengage, early enough to help |
| **Intended users** | Mentors, leadership, client HR/L&D teams (aggregate views), Data Analyst and Business Analyst |
| **Not intended for** | Automatic decisions about learners (access, grading, discipline, removal); performance management of mentors or learners; explaining why anyone leaves (the reasons are what the model weighs, not proven causes); real learner data without a privacy and access review |
| **Unit scored** | One learner on one pathway (an enrolment). A learner on two pathways has two scores |

## 3. Data

- **Source:** 17 JSON files (about 2.5 million records) of simulated learners, activity, assessments, mentor sessions,
  organisations and cohorts. Names and emails are removed before modelling. See `docs/Code_Klyro_Data_Dictionary.xlsx`.
- **Training rows:** weekly snapshots, every Sunday from 22 Mar to 27 Sep 2026 (28 dates), 404,062 rows from 48,794
  learners. Each row is one enrolment still "in play" on that date.
- **Label:** 1 if the learner reaches dropout (last real activity + 21 days) within 30 days after the snapshot date,
  otherwise 0. About 16% of rows are positive. Snapshots stop 30 days before the data ends so every label is fully known.
- **Inputs (55):** days silent and activity in the last 7/14/30 days, weekly activity trend, module progress and pace,
  project submissions (submissions, resubmissions, days since the last one), assessment scores and failures, mentor
  sessions, and learner context (pathway, type, country, prior experience,
  channel, weekly hours goal, organisation or individual). **Every input uses only records dated before the snapshot
  date**, so nothing from the future leaks in.
- **Split:** by learner, never by row: 70% train (34,155 learners), 15% validation (7,319), 15% test (7,320). No
  learner appears on both sides.

## 4. Model

Gradient boosting (LightGBM), 546 trees, learning rate 0.05, 63 leaves per tree, trained with early stopping on the
validation learners and a fixed random seed (42). Tuning four alternative settings changed validation PR-AUC by only
0.003 (0.7357 to 0.7383), so the model is limited by the information in the data, not by its settings. Explanations
use LightGBM's built-in exact SHAP values, grouped into five areas so each learner gets three different reasons.

**What changed in version 1.1:** three project-submission inputs were added after a test showed they help. Test PR-AUC
rose from 0.714 to 0.727, precision at the Priority cut from 0.807 to 0.829 and recall from 0.528 to 0.542. Client
onboarding data and project review scores were tested and left out (no gain).

## 5. Results on held-out test learners (never used for training or tuning)

| Measure | Value |
|---|---|
| ROC-AUC | 0.861 |
| PR-AUC | 0.727 |
| Brier score | 0.071 (a no-skill model scores 0.130) |
| Precision at the Priority cut (top 10%) | 0.829 - about 83 of every 100 flagged learners really reach dropout within 30 days |
| Recall at the Priority cut (top 10%) | 0.542 - the cut catches about 54% of all dropouts |
| Lift | 5.4 times the base rate |

**Comparison on the same test learners (ROC-AUC):** days-silent rule alone 0.692, logistic regression 0.790, random
forest 0.846, **LightGBM 0.861**.

**Holds up over time:** trained only on 22 Mar to 19 Jul and tested on 23 Aug onwards (with a five-week gap),
ROC-AUC is 0.855 against 0.863 for the final model on the same rows.

**Calibration:** predicted and actual risk match across risk deciles (top decile: predicted 0.809, actual 0.829;
bottom decile: 0.014 and 0.023). The largest gap in any decile or group is about 0.02.

**Performance depends on how long a learner has been silent.** Within-band ROC-AUC is 0.728 for 0 to 3 days, 0.803
for 4 to 7, 0.921 for 8 to 14 and 0.974 for 15 to 21 days. The Priority cut flags 94% of dropouts who were already
15 to 21 days silent but only 42% of those still reachable (silent 14 days or fewer). Early warning is the hard part.

## 6. Today's list (1 Nov 2026)

21,721 active learners scored: 2,172 Priority, 2,172 Watch, 17,377 Standard. Of the Priority learners, 1,278 are
**Confirmed** (also Priority on 25 Oct), 201 **Likely** and 693 **Check first** (risk rose only in the last week). 74%
of Priority learners have been silent 14 days or fewer. The main driver is assessment performance for 935 of them,
progress (including how long since a project submission) for 812, recent silence for 361 and mentor contact for 64.

## 7. Fairness checks

Checked at the same Priority cut-off by pathway, learner type, country, prior experience, acquisition channel,
organisation vs individual and mentored vs not (`model/fairness_by_group.csv`).

- **Calibration is consistent:** predicted and actual dropout agree within about 0.02 in every group.
- **Catching dropouts is similar across groups:** recall is within 7 points of the overall 0.54 for every group (largest
  gap: Organization invite channel, -6.4 points).
- **Flag rates differ because dropout rates differ.** Organisation learners (actual rate 9.7%) and mentored learners
  (11.5%) drop out less than individuals (16.7%) and learners without a mentor (18.2%), so they are flagged less often.
  A consequence: with one global cut-off, client (organisation) dashboards show fewer flagged learners and a somewhat
  lower share of their dropouts is caught (recall 0.49 against 0.55 for individuals). **Whether clients need their own
  lists or a lower cut-off is a stakeholder decision.**
- **Not checkable:** the data has no gender, age or disability fields.
- Mentored learners drop out less, but this is **not evidence that mentors cause it**.

## 8. Limitations and risks

1. **Simulated data.** Results show the method works, not how real learners behave. Expect lower numbers on real data.
2. **Thin final week.** Activity in the week of 25 to 31 Oct is much lower than earlier weeks (learning events -33%,
   module completions -55%, mentor sessions -58%). It is not known whether the data is incomplete or engagement really
   fell. Today's mean risk (0.37) is more than double the historical 0.16 because of it. **Treat today's scores as a ranking,
   not as "X% will drop out".** The Confirmed / Likely / Check first labels guard against this.
3. **Definition not yet signed off.** The 21-day rule and 30-day window are working definitions awaiting the Data
   Analyst and Business Analyst. A change means rebuilding the label and the model. (The source's own "dropped"
   status agrees with the 21-day rule for every dropped enrolment.)
4. **Reasons are not causes.** They show what the model weighs most for a learner. Suggested actions are simple rules
   for mentors to judge.
5. **Silence is not always leaving.** A learner who goes quiet and later returns can still be labelled a dropout.
6. **Mentor routing is unresolved.** The data does not say which mentor looks after which learner.
7. **Country is a model input.** It is not a top driver and can be removed if stakeholders prefer.
8. **Early warning is limited.** See section 5: the model is weakest in the first days of silence.

## 9. Privacy and ethical use

- The list and app identify learners by ID only, with no learner names or emails. They also show descriptive fields
  (organisation and cohort name, country, learner type, signup date, last mentor's name). Mentors need a secure, authorised way to look up
  who a learner ID is. That is outside this project.
- Learners should not be penalised for appearing on the list. It exists to offer help.
- The hosted demo app is public to anyone with the link because the data is simulated. **Real learner data needs a
  login, access control and sign-off from the data owner and Business Analyst before any hosted use.**
- Clients and learners should be told how flagging works. The wording is for the Business Analyst to agree.

## 10. Monitoring and retraining (proposed - for agreement)

- **Weekly:** re-run the pipeline, rebuild the list and package the app. Check the data is complete for the latest week
  before the list goes to mentors.
- **Monthly:** compare predicted against actual dropout for learners scored a month ago (precision at the Priority cut,
  recall, calibration, flag rates by group).
- **Retrain** when those measures fall clearly below the values in section 5, when the data or definitions change, or
  at least every quarter. Repeat the time-based and fairness checks after each retrain.
- **Still to test:** a 14-day prediction window.

## 11. How to reproduce

Run the scripts in `notebooks/` in order (see the repository README). The model file, results and checks are in
`model/`. The data dictionary (`docs/Code_Klyro_Data_Dictionary.xlsx`) defines every table and column.

## 12. Version history

- **1.1 (2 Dec 2026):** added project-submission inputs (55 inputs). Test PR-AUC 0.714 to 0.727; precision at the
  Priority cut 0.807 to 0.829. Client onboarding data and project review scores tested and left out. Everything
  downstream (lists, confidence labels, test report, fairness checks, app, data dictionary) rebuilt with
  `notebooks/14a_refresh_pipeline.py`.
- **1.0 (1 Dec 2026):** first release, 52 inputs. Kept in the GitHub history.
