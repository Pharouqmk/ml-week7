# Employee Remote-Working Preference Prediction Model

AnalystLab Africa · Experience Lab Internship · Week 7 · Track C (Machine Learning Engineering)
Author: Umar Muhammad

## Purpose

Predict how much of their work time a respondent would prefer to spend working remotely once COVID-19 is no longer a factor, using the 2021 Remote Working Survey (1,512 respondents, 109 questions). The output is one of three ordered classes, intended as an **aggregate planning aid** for HR and workplace-strategy teams. It must not be used to make decisions about individual employees, and predictions show association, not cause.

| Class | Survey answers | Respondents |
|---|---|---|
| `none_or_minimal` | "I would prefer not to work remotely", "Less than 10%" | 191 (12.6%) |
| `some` | 10% to 50% | 686 (45.4%) |
| `majority` | 60% to 100% | 635 (42.0%) |

## Project structure

```
ml-week7/
├── README.md, requirements.txt, .gitignore
├── data/raw/                 2020_rws.csv, 2021_rws.csv  (not committed; place them here)
├── src/
│   ├── data_prep.py          column mapping, parsers, target, feature sets, leakage exclusions
│   ├── metrics.py            overall + per-class classification metrics
│   └── train.py              baselines, ablation, tuning, final test, MLflow logging, model export
├── app/main.py               FastAPI service (/health, /model-info, /predict)
├── scripts/
│   ├── make_example_request.py   synthetic test profiles -> docs/example_requests.json
│   └── build_nb7.py              regenerates the notebook
├── tests/                    pytest: data preparation + API (valid and 20 invalid inputs)
├── notebooks/Remote_Work_Preference_Pipeline.ipynb
├── images/                   figures 01–07
├── docs/                     technical report, example requests, assignment brief
├── models/                   created by train.py: remote_pref_model.joblib, model_card.json
├── reports/                  created by train.py: experiment_results.json, test_metrics_summary.csv, mlflow_runs_export.csv
├── mlflow.db, mlartifacts/   created by train.py: MLflow tracking store and artefacts
```

## Setup and run (from the project root)

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# copy 2020_rws.csv and 2021_rws.csv into data/raw/

python src/train.py --reset                 # ~61 MLflow runs; writes models/, reports/, mlflow.db, mlartifacts/
python scripts/make_example_request.py      # writes docs/example_requests.json
pytest -v | tee reports/test_results.txt    # API + data tests; output saved as testing evidence

mlflow ui --backend-store-uri sqlite:///mlflow.db     # http://127.0.0.1:5000  (experiment: remote-work-preference-2021)
uvicorn app.main:app --reload                         # http://127.0.0.1:8000/docs
jupyter notebook notebooks/Remote_Work_Preference_Pipeline.ipynb
```

`--reset` deletes the old `mlflow.db` and `mlartifacts/` first, so a rerun does not duplicate every run.

## Method in brief

1. **Inspection:** both files loaded; 0 duplicate Response IDs within each file. Response IDs are row numbers in each file, so the two years are separate samples, not a panel. Only 11 questions are worded identically across years; the model therefore uses 2021 only.
2. **Target:** the "COVID-19 cured or eradicated" preference question, binned at under 10% / 10–50% / over 50%. A sensitivity check with 50% counted as "majority" is in the notebook.
3. **Leakage control:** the other preference questions (Q4 2020, 2021 so far, preferred hybrid frequency) are excluded because they measure the target construct. Response ID, gender and birth year are never model inputs (age is coarsened to age group; gender is used only in the fairness check).
4. **Missing values:** hybrid frequency (39% blank) and required attendance share (50% blank) are blank only when the filter question was "No"; they are set to 0 (structural zeros). No other used column has blanks.
5. **Feature sets:** A profile (8) → B + current remote-working experience and employer policy (23, deployed) → C + attitudes (34, ablation only, because attitudes are hard to collect before the prediction is needed).
6. **Models:** majority-class and "prefer what you do" rule baselines; logistic regression, decision tree, random forest, XGBoost with class weighting. Random-search tuning by 5-fold stratified CV on the 80% training split, scored by macro-F1; the held-out 20% test split is scored once.
7. **Tracking and deployment:** every run is logged to MLflow; the selected model is saved with a model card and served by FastAPI with schema validation, category checks, cross-field consistency checks and structured 422 errors.

## Headline results (test split, n = 303)

| Model | Accuracy | Macro-F1 | Balanced acc. | ROC-AUC |
|---|---|---|---|---|
| Baseline: most frequent class | 0.455 | 0.209 | 0.333 | – |
| Baseline: rule "prefer what you do" | 0.667 | 0.614 | 0.628 | – |
| **Random forest (selected)** | **0.696** | **0.655** | **0.668** | **0.825** |

The model clearly beats the majority baseline. Against the rule baseline the macro-F1 gain is small but its bootstrap 95% CI excludes zero; the accuracy gain is not statistically significant (McNemar p = 0.078). See `docs/technical_report.md`.

## Limitations

Self-reported survey answers from one 2021 sample that is not shown to be representative; a stated preference, not observed behaviour; a model driven mainly by current remote-working share; weaker recall for the small `none_or_minimal` class; Regional respondents' "majority" preference is under-predicted. Use for aggregate planning only.

## Tools and attribution

Python, pandas, NumPy, scikit-learn, XGBoost, MLflow, FastAPI, Pydantic, pytest, Matplotlib, seaborn. Data: Remote Working Survey 2020 and 2021, supplied by AnalystLab Africa. AI assistance (Claude) was used for code review and documentation.
