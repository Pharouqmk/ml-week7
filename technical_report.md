# Technical Report: Remote-Working Preference Prediction Model

AnalystLab Africa · Week 7 · Track C (Machine Learning Engineering) · Umar Muhammad

## 1. Prediction problem

Organisations redesigning hybrid policies need to anticipate how much remote working their staff will want once COVID-19 is no longer a factor. The model classifies a 2021 survey respondent's answer to *"Imagine that COVID-19 is cured or eradicated. Going forward, how much of your work time would you prefer to work remotely?"* into three ordered classes. Intended users are HR and workplace-strategy analysts planning at team or organisation level. It supports decisions such as sizing hybrid policies, desk and space planning, and targeting support; it does not support decisions about individual employees.

## 2. Data inspection

| | 2020 file | 2021 file |
|---|---|---|
| Records × columns | 1,507 × 73 | 1,512 × 109 |
| Duplicate Response IDs | 0 | 0 |
| Columns with any missing value | 14 | 53 |

Response IDs are row numbers within each file (1,507 IDs appear in both files), so they do not link people across years and the files are treated as separate samples. Only 11 questions are worded identically across years, and the remote-working questions use different reference periods (last 3 months in 2020; Q4 2020, "this year" and post-COVID in 2021). The model therefore uses only the 2021 file. In 2021, 12 columns are more than 50% blank (mostly manager-only questions and the pay-cut size question); none of these is used.

## 3. Target preparation

| Answer | Respondents | Class |
|---|---|---|
| Prefer not to work remotely | 110 | none_or_minimal |
| Less than 10% | 81 | none_or_minimal |
| 10% – 50% | 686 | some |
| 60% – 100% | 635 | majority |

Boundary reasoning: under 10% is less than half a day a week, which is practically office-based; 50% is the modal answer (279 people, the classic "half and half" hybrid) and is kept in "some" so that "majority" means mostly remote. A sensitivity check moving 50% into "majority" changes the split to 191 / 407 / 914, so the boundary choice is documented rather than hidden. The classes are imbalanced (12.6% / 45.4% / 42.0%); the target has no missing values.

## 4. Feature engineering and leakage control

Features are built in `src/data_prep.py`. Columns are located by position and validated against a fragment of the question text, so a re-ordered file fails loudly.

Percentage answers are parsed to 0–100 ("Less than 10%" → 5, "Rarely or never" / "prefer not" → 0). Agreement, likelihood and positive/negative scales are mapped to 1–5. Tenure and organisation size become ordered ranks. Birth year becomes an age group (18–29 … 60+). Hybrid frequency and required attendance share are blank only when the filter question was "No", so blanks become 0 (structural zeros, not imputation).

Excluded from every feature set: Response ID (row label), gender (sensitive; used only in the fairness check), birth year (replaced by age group), the target, and the three other preference questions (preferred share in Q4 2020, preferred share so far in 2021, preferred hybrid frequency), which measure the same construct as the target and would leak it.

| Set | Contents | Features |
|---|---|---|
| A profile | tenure, org size, age group, industry, occupation, household, Metro/Regional, manages people | 8 |
| **B + experience & policy (deployed)** | + current remote share (Q4 2020, 2021), hybrid frequency, required attendance, policy and organisational-support statements, attendance policy, most supportive party, policy updated, worked a hybrid day | 23 |
| C + attitudes (ablation) | + policy satisfaction, views on collaboration, promotion and breaks, employer benefit, post-COVID expectations, self-reported productivity, pay-cut interest | 34 |

Set B is deployed because it reflects information an employer could realistically hold or collect; set C's attitude questions improve CV macro-F1 (0.722 vs 0.664 for random forest) but sit close to the outcome. The strongest numeric correlation is between the two current-share questions (r = 0.83); dropping the Q4 2020 share lowers random-forest CV macro-F1 only from 0.683 to 0.676, so both are kept and the redundancy is reported. Categories with fewer than 15 training respondents are grouped by the one-hot encoder.

## 5. Baselines and models

Stratified 80/20 split (random_state 42): train 1,209 (153 / 548 / 508), test 303 (38 / 138 / 127).

Two baselines: always predict the most frequent class, and a rule "people prefer what they already do" (current 2021 share mapped to the same bins). Four model families were trained with class weighting (balanced sample weights for XGBoost). Each was tuned by random search with 5-fold stratified CV on the training split, scored by macro-F1. Each family's best configuration was refitted on the full training split and scored once on the test split. The model with the best CV score (random forest: 200 trees, min_samples_leaf 5, max_features 0.5) was selected; the test split was not used for selection.

## 6. Evaluation

| Model (test, n = 303) | Accuracy | Balanced acc. | Macro-F1 | Quadratic κ | ROC-AUC (OvR) |
|---|---|---|---|---|---|
| Most frequent class | 0.455 | 0.333 | 0.209 | 0.000 | – |
| Rule: prefer what you do | 0.667 | 0.628 | 0.614 | 0.538 | – |
| Logistic regression | 0.654 | 0.664 | 0.618 | 0.597 | 0.810 |
| Decision tree | 0.670 | 0.630 | 0.618 | 0.549 | 0.788 |
| **Random forest (selected)** | **0.696** | **0.668** | **0.655** | **0.587** | **0.825** |
| XGBoost | 0.667 | 0.666 | 0.632 | 0.564 | 0.810 |

Per class (random forest): none_or_minimal precision 0.44 / recall 0.58 / F1 0.50; some 0.69 / 0.73 / 0.71; majority 0.83 / 0.69 / 0.76.

Confusion matrix (rows actual, columns predicted; none / some / majority):

```
none      22   14    2
some      21  101   16
majority   7   32   88
```

97% of predictions are correct or one class away; 9 respondents (3%) are off by two classes. Prediction confidence is informative: when the top probability is above 0.7 the model is right 79% of the time, and when it is 0.5 or below, 50% of the time. The API returns a low-confidence warning in that case.

**Comparison with the rule baseline.** Bootstrap 95% CIs (2,000 resamples of the test set): accuracy difference +0.030 (0.000 to 0.059); macro-F1 difference +0.040 (0.009 to 0.072). McNemar's exact test on accuracy gives p = 0.078. The honest conclusion is that the model's advantage over "people prefer what they already do" is real but modest: it comes mainly from better recall on the minority class (0.58 vs 0.50), not from overall accuracy.

**Feature contributions** (permutation importance on the test split, macro-F1, summed by group): current remote-working share 0.348; employer attendance and policy design 0.047; organisational support statements 0.036; profile 0.023. The model is mainly saying that people who already work remotely want to keep doing so, refined by employer policy and support.

**Class fairness and subgroups** (cross-validated predictions on all 1,512 respondents): accuracy is 0.711 for both women and men; 0.669–0.729 across age groups (lowest for 60+); 0.720 Metro vs 0.680 Regional. For Regional respondents the model predicts "majority" for 34.6% while 45.0% actually chose it, so their appetite for remote work is under-estimated. Any aggregate forecast for a mostly regional workforce should be adjusted upward or reported with this caveat.

## 7. MLflow experiment tracking

Experiment `remote-work-preference-2021` holds 61 runs tagged by `run_kind`: 2 baselines, 12 feature-set ablations, 43 tuning trials and 4 final test evaluations. Each run logs parameters, CV metrics (and test metrics for final runs), a confusion-matrix figure and a model spec. The selected run is tagged `best=true` and holds the logged sklearn model with an input signature. Runs can be compared in the MLflow UI by sorting on `cv_f1_macro`.

## 8. API implementation and testing

`app/main.py` (FastAPI) loads the model and model card at start-up and exposes `GET /health`, `GET /model-info` (classes, features, allowed categories, metrics, disclaimer) and `POST /predict`. Pydantic validates types, ranges (age 18–90, shares 0–100, Likert 1–5) and fixed choice lists. Industry, occupation and household are checked against the categories seen in training. Two cross-field rules reject contradictory inputs (attendance policy vs required share; worked hybrid vs hybrid frequency). Invalid requests get HTTP 422 with a structured list of field-level problems and no prediction. Responses return the class, a readable label, all three probabilities, confidence, model version, warnings and a responsible-use disclaimer.

`tests/test_api.py` checks health, model info, three synthetic profiles, that the API's probabilities equal a direct model call, that a mostly-remote profile gets a higher "majority" probability than an office-based one, and 20 invalid-input cases. Synthetic test profiles are used, not real respondents.

## 9. Limitations

The data are self-reported and come from one 2021 sample that is not shown to be nationally representative. The target is a stated hypothetical preference, not observed behaviour. Results show association, not cause. The model adds modest value over a one-line rule and depends heavily on current remote share, so it is weakest for people whose situation is changing. Recall for the small none_or_minimal class is 0.58. Regional respondents are under-predicted for "majority". The model is trained on 2021 answers and may drift as norms change. It should be used for aggregate planning only, never for decisions about an individual.
