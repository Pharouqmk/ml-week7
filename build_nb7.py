import nbformat as nbf
nb = nbf.v4.new_notebook(); cells = []
def md(t): cells.append(nbf.v4.new_markdown_cell(t.strip("\n")))
def code(t): cells.append(nbf.v4.new_code_cell(t.strip("\n")))

md(r"""
# Employee Remote-Working Preference Prediction Model
**AnalystLab Africa · Machine Learning Engineering track · Week 7**

**Author:** Umar Muhammad  |  **Data:** Remote Working Survey 2021 (1,512 respondents, 109 questions) with the 2020 survey (1,507 respondents, 73 questions) used for comparison of structure

> **Survey data, not experiments.** All answers are self-reported. Predictions show association, not cause, and the samples are not claimed to be nationally representative. Privacy: this notebook shows only aggregate results; the raw files and respondent-level tables are not part of the published repository.

---
## 0. Business problem (Common Task 1)
| Item | Answer |
|---|---|
| **Problem** | Organisations are redesigning remote and hybrid policies. They need to anticipate how much remote working their staff will want once COVID-19 is no longer a factor |
| **Why it matters** | Offices, equipment, support and retention all depend on how much remote time people expect; guessing wrong costs money and goodwill |
| **Prediction task** | Classify a respondent's *preferred post-COVID share of work time spent remotely* into three ordered classes: **none or minimal**, **some**, **majority** |
| **Intended users** | HR and workplace-strategy analysts planning at team or organisation level |
| **Decisions supported** | Sizing hybrid policies and space, targeting support to groups likely to want more flexibility, **not** decisions about individual employees |
| **Limitations of the evidence** | Self-reported answers, one survey wave, different survey structure in 2020, no measured productivity, a sample that is not shown to be representative |

**Notebook map:** inspect both surveys → prepare the target → choose leakage-safe features → baselines → experiments tracked in MLflow → evaluation, class fairness and subgroup checks → API → limitations.
""")

md("## 1. Setup")
code(r"""
%matplotlib inline
import json, re, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns, joblib, mlflow
from scipy import stats
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.metrics import confusion_matrix, f1_score, accuracy_score, roc_curve, roc_auc_score
from sklearn.utils.class_weight import compute_sample_weight

ROOT = Path("..").resolve(); sys.path.insert(0, str(ROOT))
from src.data_prep import *
from src.metrics import evaluate_classifier
from src.train import make_pipeline, fit_pipeline, SEED, FAMILY_NAMES

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", palette="deep"); plt.rcParams.update({"figure.dpi": 100, "axes.titlesize": 13, "axes.titleweight": "bold"})
PAL = sns.color_palette("deep"); IMG = ROOT / "images"; IMG.mkdir(exist_ok=True)
def save_fig(name): plt.tight_layout(); plt.savefig(IMG / name, dpi=150, bbox_inches="tight"); plt.show()
""")

md(r"""
## 2. Inspecting the two surveys (Common Task 2)
### 2.1 Structure, identifiers and duplicates
""")
code(r"""
d21 = pd.read_csv(ROOT / "data/raw/2021_rws.csv", encoding="utf-8-sig"); d20 = pd.read_csv(ROOT / "data/raw/2020_rws.csv", encoding="utf-8-sig")
struct = pd.DataFrame({"records": [len(d20), len(d21)], "columns": [d20.shape[1], d21.shape[1]],
                       "duplicate Response IDs": [int(d20["Response ID"].duplicated().sum()), int(d21["Response ID"].duplicated().sum())],
                       "rows identical except the ID": [int(d20.drop(columns="Response ID").duplicated().sum()), int(d21.drop(columns="Response ID").duplicated().sum())],
                       "columns with any missing value": [int(d20.isna().any().sum()), int(d21.isna().any().sum())]}, index=["2020", "2021"])
display(struct)
overlap = len(set(d20["Response ID"]) & set(d21["Response ID"]))
print(f"Response IDs that appear in BOTH files: {overlap}. They are only row numbers inside each file (the survey platform numbered each file from 1),")
print("so they do NOT identify the same person in 2020 and 2021. The two files are separate samples, not a panel.")
""")
md(r"""
INTERP_STRUCT

### 2.2 Common and year-specific questions
""")
code(r"""
norm = lambda s: re.sub(r"\s+", " ", s.strip().lower())
q20 = {norm(c): c for c in d20.columns}; q21 = {norm(c): c for c in d21.columns}
common = sorted(set(q20) & set(q21))
print(f"Questions with identical wording in both files: {len(common)} (2020 has {len(q20) - len(common)} other questions, 2021 has {len(q21) - len(common)} other questions)")
for c in common: print("  -", c[:105])
""")
md(r"""
INTERP_COMMON

### 2.3 Missing values, structural missingness and category consistency (2021)
""")
code(r"""
miss = d21.isna().mean().mul(100).sort_values(ascending=False)
band = pd.cut(miss, bins=[-0.1, 0, 5, 25, 50, 100], labels=["none", "1-5%", "5-25%", "25-50%", "over 50%"]).value_counts().reindex(["none", "1-5%", "5-25%", "25-50%", "over 50%"])
display(band.rename("questions").to_frame())
print("Columns used by the model (percent missing in the raw file):")
cols = load_2021().columns; used = {k: v for k, v in COLUMNS.items()}
raw_pos = {k: d21.columns[v[0]] for k, v in COLUMNS.items()}
mm = pd.Series({k: d21[raw_pos[k]].isna().mean() * 100 for k in ["TARGET_RAW", "remote_share_2021", "remote_share_q4_2020", "hybrid_frequency_now", "required_attendance_share", "attendance_policy", "worked_hybrid_day", "policy_suits_me", "supportive_party", "pay_cut_interest", "manages_people"]}).round(1)
display(mm.rename("% missing").to_frame())
variants = 0
for c in d21.columns:
    if d21[c].dtype == object:
        u = d21[c].dropna().astype(str).unique(); variants += int(len({re.sub(r"\s+", " ", x.strip().lower()) for x in u}) != len(u))
print("Text columns whose answers differ only by spaces or capital letters:", variants)
""")
md(r"""
INTERP_MISSING

### 2.4 Reference periods and comparability
The 2020 survey asks about the *last three months* and *last year*; the 2021 survey asks about the *last quarter of last year* and *this year so far*, and adds hybrid-work, policy and management questions. These answers must **not** be treated as equivalent, so this project models **2021 only** (as the brief specifies) and uses 2020 only to document the differences in structure.

## 3. Success criteria (Common Task 3)
| # | Measurable criterion | Where checked |
|---|---|---|
| 1 | The target classes are defined from the real answers, with documented boundaries and no missing labels | Section 4 |
| 2 | No feature leaks the target (preference questions, identifiers and the target excluded; checked by an automated test) | Section 5, `tests/` |
| 3 | The best model beats **both** a majority-class baseline **and** a simple rule baseline on a held-out stratified test split, judged on macro F1 as well as accuracy | Sections 8 – 9 |
| 4 | Performance is reported per class (not only overall), with a check of the minority class | Section 9 |
| 5 | Every experiment is tracked in MLflow and the selection is reproducible | Section 7 |
| 6 | The API validates input and returns a structured prediction; invalid input returns HTTP 422 and no prediction | Section 13, `tests/` |
| 7 | Subgroup performance (gender, age group, Metro/Regional) is examined for large gaps | Section 11 |

## 4. Preparing the target
The question: *"Imagine that COVID-19 is cured or eradicated. Going forward, how much of your work time would you prefer to work remotely?"* has 12 answer levels and **no missing answers**. The classes are **not** in the data, so they are created.
""")
code(r"""
df = load_2021(); t = build_model_table(df)
order = ["I would prefer not to work remotely", "Less than 10% of my time"] + [f"{p}%" for p in range(10, 101, 10)]
raw_counts = df["TARGET_RAW"].str.strip().map(lambda s: s if s in order else next((o for o in order if s.startswith(o.split(" -")[0])), s)).value_counts()
lvl = pd.DataFrame({"answer": df["TARGET_RAW"].str.strip().str.replace(r" - .*", "", regex=True), "pct": parse_percent(df["TARGET_RAW"]), "class": t["target"]})
tab = lvl.groupby(["pct", "answer", "class"]).size().rename("respondents").reset_index().sort_values("pct")
tab["share_%"] = (tab.respondents / len(lvl) * 100).round(1); display(tab)
cls_counts = t["target"].value_counts().reindex(TARGET_CLASSES); display((cls_counts.to_frame("respondents").assign(share_pct=(cls_counts / len(t) * 100).round(1))))
fig, ax = plt.subplots(1, 2, figsize=(14, 4.6))
cmap = {"none_or_minimal": PAL[3], "some": PAL[0], "majority": PAL[2]}
ax[0].bar([f"{a}" for a in tab.answer.str.slice(0, 22)], tab.respondents, color=[cmap[c] for c in tab["class"]]); plt.setp(ax[0].get_xticklabels(), rotation=60, ha="right", fontsize=8)
ax[0].set_title("Figure 1a — The 12 answer levels, coloured by class", fontsize=12); ax[0].set_xlabel("Preferred share of time working remotely"); ax[0].set_ylabel("Respondents")
bars = ax[1].bar(["No or minimal\n(under 10%)", "Some\n(10% to half)", "Majority\n(over half)"], cls_counts.values, color=[cmap[c] for c in TARGET_CLASSES]); ax[1].bar_label(bars, padding=2)
ax[1].set_title("Figure 1b — The three classes (class imbalance)", fontsize=12); ax[1].set_xlabel("Target class"); ax[1].set_ylabel("Respondents")
save_fig("01_target_distribution.png")
""")
md(r"""
**Class boundaries and why**
* **None or minimal (under 10%): 191 respondents, 12.6%.** "Would prefer not to work remotely" (110) and "Less than 10% of my time" (81). Under 10% is less than half a day a fortnight, which is practically no remote working.
* **Some (10% up to and including half): 686, 45.4%.** From one day in ten to "about half". Half is *not* a majority, so it stays here.
* **Majority (more than half, 60% – 100%): 635, 42.0%.** People who want to work remotely most of the time.
* The boundaries follow the natural meaning of the answers (nothing / some / more than half). The classes are **ordered**, so a miss between neighbouring classes is less serious than a miss between the extremes, and ordinal metrics are reported too.
* **Class imbalance:** the "none or minimal" class is only 12.6% (3.6 times smaller than "some"). Overall accuracy alone would hide poor performance on this class, so models use balanced class weights, and macro F1, balanced accuracy and per-class recall are reported.
* Because 50% sits exactly on a boundary, a sensitivity check shows the effect of moving it:
""")
code(r"""
pct = parse_percent(df["TARGET_RAW"])
alt = pd.cut(pct, bins=[-1, 9.99, 40.01, 100.01], labels=["none_or_minimal", "some", "majority"]).astype(str)
sens = pd.DataFrame({"Chosen: half counts as 'some'": t["target"].value_counts(), "Alternative: half counts as 'majority'": alt.value_counts()}).reindex(TARGET_CLASSES)
sens.loc["Total"] = sens.sum(); sens
""")
md(r"""
Moving "about half" into the majority class would make *majority* the largest class (56%) and merge a distinct group (people who want a true 50/50 split) with those who want to work mostly remotely. The chosen boundary keeps the three classes meaningful and the largest class below half of the sample.

## 5. Choosing features without leaking the answer
The scenario: *an analyst wants to estimate how much remote working people will want, using who they are, what they currently do and what their employer's policy looks like, **without** asking the preference question itself.* Therefore:
""")
code(r"""
leak = pd.DataFrame([(k, v) for k, v in EXCLUDED.items()], columns=["column", "why it is excluded from every feature set"]); display(leak)
fs = pd.DataFrame({name: {"numeric / ordinal": len(v["num"]), "binary": len(v["bin"]), "categorical": len(v["cat"]), "total": len(v["num"]) + len(v["bin"]) + len(v["cat"])} for name, v in FEATURE_SETS.items()}).T
display(fs)
print("Set A (profile): ", PROFILE_NUM + PROFILE_CAT + PROFILE_BIN)
print("Set B adds (current remote-working experience and employer policy):", EXPERIENCE_NUM + EXPERIENCE_CAT + EXPERIENCE_BIN)
print("Set C adds (attitudes, asked in the same survey wave as the target):", ATTITUDE_NUM + ATTITUDE_BIN)
""")
md(r"""
* **Set A, profile only:** age group, industry, occupation, household, Metro/Regional, tenure, organisation size, manages people.
* **Set B, profile + remote-working experience and employer policy (deployed):** adds the share of time actually spent remotely (last quarter of 2020 and 2021), hybrid and attendance arrangements, whether the policy was updated, how much choice the policy gives, and organisational-support statements. These describe *what happens*, not what the person *wants*.
* **Set C, plus attitudes:** adds satisfaction with the policy, views on collaboration, wellbeing, productivity and pay-cut interest. Those are attitudes measured in the same sitting as the target, so they partly restate the preference. C is a **comparison only** (Section 7) to show how much accuracy attitudes would add.
* **Excluded for leakage:** the two other preference questions (same construct as the target in other reference periods) and the *preferred hybrid frequency*.
* **Gender and birth year are not features.** Age is converted to an age group, and gender is used only to check fairness (Section 11). **Response ID** is never used.

### Preprocessing decisions
| Variable type | Treatment | Reason |
|---|---|---|
| Percent answers ("Less than 10%", "50% - about half", …) | Converted to numbers (0, 5, 10 … 100) | Preserves order and distance |
| Agree/disagree and positive/negative scales | Coded 1 – 5 | Ordered; the same coding in every column |
| Yes/No | 1 / 0 | Binary |
| Tenure and organisation size | Ordered ranks | Natural order |
| Industry, occupation, household, Metro/Regional, age group, attendance policy | One-hot encoding; categories with fewer than 15 respondents are pooled | Unordered; avoids tiny columns |
| Questions asked only of some respondents (hybrid frequency, required attendance share) | "Not asked" becomes 0, and the Yes/No gate question is also a feature | Structural missingness, not a missing value to impute; no answer is invented |
| Numeric scaling | Standardised for logistic regression only | Trees do not need it |

### Redundancy check
""")
code(r"""
num_b = FEATURE_SETS["B_profile_experience"]["num"]
cm = t[num_b].corr(); iu = np.triu_indices_from(cm, 1)
pairs = pd.DataFrame({"a": cm.index[iu[0]], "b": cm.columns[iu[1]], "r": cm.values[iu]}).assign(abs_r=lambda d: d.r.abs()).sort_values("abs_r", ascending=False)
display(pairs.head(6).round(2)[["a", "b", "r"]])
fig, ax = plt.subplots(figsize=(10, 7.5)); sns.heatmap(cm, cmap="coolwarm", center=0, vmin=-1, vmax=1, ax=ax, cbar_kws={"label": "Pearson correlation"}, xticklabels=True, yticklabels=True)
ax.set_title("Figure 2 — Correlation among numeric features (set B)"); ax.set_xlabel("Feature"); ax.set_ylabel("Feature"); plt.setp(ax.get_xticklabels(), rotation=60, ha="right", fontsize=8); plt.setp(ax.get_yticklabels(), fontsize=8)
save_fig("02_feature_correlation.png")
yv = t["target"].map({c: i for i, c in enumerate(TARGET_CLASSES)}).values
tr_i, te_i = train_test_split(np.arange(len(t)), test_size=0.2, stratify=yv, random_state=SEED)   # identical to src/train.py
Xall = t.drop(columns="target"); ytr, yte = yv[tr_i], yv[te_i]; Xtr, Xte = Xall.iloc[tr_i], Xall.iloc[te_i]
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
def cvf1(pipe, X): return f1_score(ytr, cross_val_predict(pipe, X, ytr, cv=cv), average="macro")
print("RF macro-F1 (5-fold CV, training split) with all set-B features        :", round(cvf1(make_pipeline("rf", "B_profile_experience", {"n_estimators": 200, "min_samples_leaf": 5, "max_features": 0.5}), Xtr), 3))
nb = [c for c in num_b if c != "remote_share_q4_2020"]
tmp = FEATURE_SETS["B_profile_experience"]["num"]; FEATURE_SETS["B_profile_experience"]["num"] = nb
print("RF macro-F1 (5-fold CV, training split) without remote_share_q4_2020     :", round(cvf1(make_pipeline("rf", "B_profile_experience", {"n_estimators": 200, "min_samples_leaf": 5, "max_features": 0.5}), Xtr), 3))
FEATURE_SETS["B_profile_experience"]["num"] = tmp
""")
md(r"""
INTERP_REDUNDANCY

## 6. Split and baselines
A **stratified 80/20 split** (random state 42) keeps the class mix identical in both parts: train 1,209 respondents (153 / 548 / 508 per class), test 303 (38 / 138 / 127). All model selection (tuning and feature-set choice) uses 5-fold stratified cross-validation **inside the training split**; the test split is scored once, at the end.

Two baselines set the bar:
1. **Most frequent class:** always predict "some" (45.5% correct on the test split).
2. **Rule, "people prefer what they already do":** map each person's *current* remote share (2021) to the three classes with the same boundaries. It needs no learning, so it is a demanding, realistic baseline.

## 7. Experiments tracked in MLflow
`python src/train.py` runs everything below (about 2 minutes) and logs **parameters, metrics, tags and artefacts** for every run into `mlflow.db`.

| Stage | Runs | What it answers |
|---|---|---|
| Baselines | 2 | The bar to beat |
| Feature-set ablation | 12 (3 feature sets × 4 model families, default settings) | How much does each kind of information help? |
| Tuning on set B | 43 (random search: logistic regression 6, decision tree 10, random forest 12, XGBoost 15), scored by 5-fold cross-validated macro F1 | Best settings per family |
| Final evaluation | 4 (best of each family, refitted on the training split, scored once on the test split) | Compare models fairly |
""")
code(r"""
res = json.load(open(ROOT / "reports/experiment_results.json"))
mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
runs = mlflow.search_runs(experiment_names=["remote-work-preference-2021"], order_by=["start_time ASC"])
print(f"{len(runs)} tracked runs; by kind:", runs["tags.run_kind"].value_counts().to_dict())
ab = pd.DataFrame([{"feature_set": k.split("|")[0], "model": FAMILY_NAMES[k.split("|")[1]], "cv_macro_F1": v["f1_macro"], "cv_accuracy": v["accuracy"]} for k, v in res["ablation"].items()])
piv = ab.pivot(index="model", columns="feature_set", values="cv_macro_F1").round(3); display(piv)
tr_scores = pd.DataFrame(res["trial_scores"])
fig, ax = plt.subplots(1, 2, figsize=(14, 4.8))
piv.T.plot(kind="bar", ax=ax[0], width=0.8); ax[0].axhline(0.209, color="k", ls=":", label="Most-frequent baseline (0.21)"); ax[0].set_xticklabels(["A: profile", "B: + experience\n& policy", "C: + attitudes"], rotation=0)
ax[0].set_title("Figure 3a — Which information helps? (5-fold CV macro F1, training split)", fontsize=11); ax[0].set_xlabel("Feature set"); ax[0].set_ylabel("Macro F1"); ax[0].legend(fontsize=7.5)
for i, fam in enumerate(["logreg", "tree", "rf", "xgb"]):
    s = tr_scores[tr_scores.family == fam].cv_f1_macro; ax[1].scatter([i] * len(s), s, s=45, color=PAL[i], alpha=.8)
ax[1].set_xticks(range(4)); ax[1].set_xticklabels([FAMILY_NAMES[f] for f in ["logreg", "tree", "rf", "xgb"]], rotation=15); ax[1].set_title("Figure 3b — Tuning trials (CV macro F1; set B)", fontsize=11); ax[1].set_xlabel("Model family"); ax[1].set_ylabel("Macro F1")
save_fig("03_ablation_and_tuning.png")
display(pd.DataFrame({FAMILY_NAMES[f]: {"best CV macro F1": round(v["cv"]["f1_macro"], 3), "CV accuracy": round(v["cv"]["accuracy"], 3), "CV ROC-AUC": round(v["cv"]["roc_auc"], 3), "best settings": str(v["params"])} for f, v in res["tuning_best"].items()}).T)
""")
md(r"""
INTERP_EXPERIMENTS

## 8. Results on the held-out test split
""")
code(r"""
summ = pd.DataFrame(res["test_summary"]); short = {"Baseline: most frequent class": "Most frequent", "Baseline: rule 'prefer what you do'": "Rule: prefer\nwhat you do"}
cols = ["model", "accuracy", "balanced_accuracy", "precision_macro", "recall_macro", "f1_macro", "quadratic_kappa", "adjacent_accuracy", "roc_auc_ovr_macro"]
display(summ[cols].round(3))
fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
labels = [short.get(m, m.replace(" (selected)", "\n(selected)").replace("Logistic regression", "Logistic\nregression").replace("Decision tree", "Decision\ntree").replace("Random forest", "Random\nforest")) for m in summ.model]
for a_, metric, ttl in zip(ax, ["accuracy", "f1_macro", "balanced_accuracy"], ["Accuracy", "Macro F1", "Balanced accuracy"]):
    bars = a_.bar(labels, summ[metric], color=[PAL[7], PAL[7], PAL[0], PAL[1], PAL[3], PAL[2]]); a_.bar_label(bars, fmt="%.3f", padding=2, fontsize=8)
    a_.set_title(f"Figure 4{'abc'[['accuracy','f1_macro','balanced_accuracy'].index(metric)]} — Test {ttl}", fontsize=12); a_.set_xlabel("Model"); a_.set_ylabel(ttl); a_.set_ylim(0, 0.85); plt.setp(a_.get_xticklabels(), fontsize=7.5)
save_fig("04_test_metrics.png")
pc = summ[["model", "precision_none_or_minimal", "recall_none_or_minimal", "f1_none_or_minimal", "precision_some", "recall_some", "precision_majority", "recall_majority", "f1_majority"]].round(3); display(pc)
""")
md(r"""
INTERP_RESULTS

### 8.1 Confusion matrices and ROC curves
""")
code(r"""
model = joblib.load(ROOT / "models/remote_pref_model.joblib"); card = json.load(open(ROOT / "models/model_card.json"))
feats = card["features"]["numeric"] + card["features"]["categorical"]
proba = model.predict_proba(Xte[feats]); pred = proba.argmax(1); rule = pd.cut(Xte["remote_share_2021"], bins=[-1, 9.99, 50.01, 100.01], labels=[0, 1, 2]).astype(int).values
assert abs(accuracy_score(yte, pred) - card["test_metrics"]["accuracy"]) < 1e-9, "the saved model does not reproduce the reported test accuracy"
names = ["No or minimal", "Some", "Majority"]
fig, ax = plt.subplots(1, 3, figsize=(17, 4.9))
for a_, (lab, p) in zip(ax[:2], [("Selected random forest", pred), ("Rule: prefer what you do", rule)]):
    cmn = confusion_matrix(yte, p, labels=[0, 1, 2]); cmr = cmn / cmn.sum(1, keepdims=True)
    sns.heatmap(cmr, annot=np.array([[f"{cmn[i, j]}\n({cmr[i, j] * 100:.0f}%)" for j in range(3)] for i in range(3)]), fmt="", cmap="Blues", cbar=False, ax=a_, xticklabels=names, yticklabels=names, vmin=0, vmax=1)
    a_.set_title(f"Figure 5 — Confusion matrix (test): {lab}", fontsize=11); a_.set_xlabel("Predicted class"); a_.set_ylabel("Actual class")
for i, nm in enumerate(names):
    fpr, tpr, _ = roc_curve((yte == i).astype(int), proba[:, i]); ax[2].plot(fpr, tpr, lw=2, label=f"{nm} (AUC {roc_auc_score((yte == i).astype(int), proba[:, i]):.2f})")
ax[2].plot([0, 1], [0, 1], "k--", lw=1, label="Chance"); ax[2].set_title("Figure 6 — ROC curves, one class vs the rest (test)", fontsize=11); ax[2].set_xlabel("False-positive rate"); ax[2].set_ylabel("True-positive rate"); ax[2].legend(fontsize=8)
save_fig("05_confusion_and_roc.png")
""")
md(r"""
INTERP_CONFUSION

### 8.2 Is the model really better than the simple rule? (uncertainty)
With only 303 test respondents, a gap of a few points may be luck. Two checks: a bootstrap interval for the **difference** between the model and the rule, and McNemar's test on the respondents where exactly one of them is right.
""")
code(r"""
rng = np.random.default_rng(SEED); n = len(yte); d_acc, d_f1, acc_m = [], [], []
for _ in range(2000):
    i = rng.integers(0, n, n); acc_m.append(accuracy_score(yte[i], pred[i]))
    d_acc.append(accuracy_score(yte[i], pred[i]) - accuracy_score(yte[i], rule[i]))
    d_f1.append(f1_score(yte[i], pred[i], average="macro") - f1_score(yte[i], rule[i], average="macro"))
ci = lambda x: np.percentile(x, [2.5, 97.5]).round(3)
b = int(((pred == yte) & (rule != yte)).sum()); c = int(((pred != yte) & (rule == yte)).sum())
mc = stats.binomtest(b, b + c, 0.5)
out = pd.DataFrame({"value": [f"{accuracy_score(yte, pred):.3f}  (95% CI {ci(acc_m)[0]} – {ci(acc_m)[1]})", f"{np.mean(d_acc):+.3f}  (95% CI {ci(d_acc)[0]} – {ci(d_acc)[1]})",
                              f"{np.mean(d_f1):+.3f}  (95% CI {ci(d_f1)[0]} – {ci(d_f1)[1]})", f"model right & rule wrong: {b};  rule right & model wrong: {c}", f"{mc.pvalue:.3f}"]},
                   index=["Model accuracy", "Accuracy difference, model minus rule", "Macro-F1 difference, model minus rule", "Respondents where only one is right", "McNemar exact test p-value"])
display(out)
""")
md(r"""
INTERP_UNCERTAINTY

## 9. Which features matter?
Permutation importance on the test split: each feature is shuffled and the drop in macro F1 is measured (bigger drop = more important).
""")
code(r"""
imp = pd.DataFrame(res["importance"]); top = imp.head(12).iloc[::-1]
groups = {"Current remote-working share": ["remote_share_2021", "remote_share_q4_2020", "hybrid_frequency_now_pct", "worked_hybrid_day"],
          "Employer attendance and policy design": ["required_attendance_share_pct", "attendance_policy", "policy_choose_how_much", "policy_choose_days", "manager_discretion", "employer_updated_policy"],
          "Organisational support statements": ["org_encouraged", "org_prepared", "common_in_org", "easy_permission", "supportive_party"],
          "Profile (age, industry, occupation, household, region, size, tenure, manager)": ["age_group", "industry", "occupation", "household", "metro_regional", "org_size_rank", "tenure_rank", "manages_people"]}
g = pd.Series({k: imp[imp.feature.isin(v)].importance.clip(lower=0).sum() for k, v in groups.items()}).sort_values()
fig, ax = plt.subplots(1, 2, figsize=(15, 5.2))
ax[0].barh(top.feature, top.importance, xerr=top.sd, color=PAL[0], capsize=2); ax[0].set_title("Figure 7a — Permutation importance (drop in test macro F1)", fontsize=11); ax[0].set_xlabel("Mean drop in macro F1"); ax[0].set_ylabel("Feature")
ax[1].barh([k[:42] for k in g.index], g.values, color=PAL[3]); ax[1].set_title("Figure 7b — Importance by group of features", fontsize=11); ax[1].set_xlabel("Summed drop in macro F1"); ax[1].set_ylabel("Feature group")
save_fig("06_feature_importance.png")
display(g.sort_values(ascending=False).round(3).to_frame("summed importance"))
""")
md(r"""
INTERP_IMPORTANCE

## 10. Error analysis
""")
code(r"""
cm_m = confusion_matrix(yte, pred, labels=[0, 1, 2])
err = pd.DataFrame({"count": [int(((pred - yte) == 0).sum()), int((np.abs(pred - yte) == 1).sum()), int((np.abs(pred - yte) == 2).sum())]}, index=["Correct", "Off by one class (adjacent)", "Off by two classes (extreme to extreme)"])
err["share_%"] = (err["count"] / len(yte) * 100).round(1); display(err)
conf = pd.DataFrame(proba, columns=TARGET_CLASSES); conf["max"] = proba.max(1); conf["ok"] = pred == yte
bins = pd.cut(conf["max"], [0, 0.5, 0.6, 0.7, 1.0]); calib = conf.groupby(bins).ok.agg(["size", "mean"]).rename(columns={"size": "respondents", "mean": "share_correct"}).round(3); display(calib)
""")
md(r"""
INTERP_ERRORS

## 11. Fairness and subgroup check
Gender and age are **not** inputs, but their performance should still be examined. To get enough respondents per group, predictions for **all 1,512 respondents** are produced by 5-fold cross-validation (each person is predicted by a model that never saw them), using the selected settings.
""")
code(r"""
sel_params = {k: (None if v == "None" else (float(v) if re.match(r"^-?\d+\.\d+$", str(v)) else (int(v) if re.match(r"^-?\d+$", str(v)) else v))) for k, v in card["params"].items()}
pipe_cv = make_pipeline("rf", "B_profile_experience", sel_params)
cv_pred = cross_val_predict(pipe_cv, Xall[feats], yv, cv=StratifiedKFold(5, shuffle=True, random_state=SEED))
print("Cross-validated accuracy on all respondents:", round(accuracy_score(yv, cv_pred), 3), "| macro F1:", round(f1_score(yv, cv_pred, average="macro"), 3))
rows = []
for var, series in [("Gender", t["gender"]), ("Age group", t["age_group"]), ("Metro/Regional", t["metro_regional"])]:
    for g_, idx in series.groupby(series).groups.items():
        idx = np.array([t.index.get_loc(i) for i in idx])
        if len(idx) < 30: continue
        rows.append({"variable": var, "group": g_, "n": len(idx), "accuracy": accuracy_score(yv[idx], cv_pred[idx]), "macro_F1": f1_score(yv[idx], cv_pred[idx], average="macro"),
                     "recall_none_minimal": ((cv_pred[idx] == 0) & (yv[idx] == 0)).sum() / max((yv[idx] == 0).sum(), 1),
                     "share_predicted_majority": (cv_pred[idx] == 2).mean(), "share_actually_majority": (yv[idx] == 2).mean()})
fair = pd.DataFrame(rows).round(3); display(fair)
fig, ax = plt.subplots(1, 2, figsize=(14, 4.8)); lab = fair.variable.str.slice(0, 6) + ": " + fair.group.astype(str)
ax[0].barh(lab[::-1], fair.accuracy[::-1], color=PAL[0]); ax[0].axvline(accuracy_score(yv, cv_pred), color="k", ls="--", label="All respondents"); ax[0].set_xlim(0.4, 0.85); ax[0].legend()
ax[0].set_title("Figure 8a — Accuracy by subgroup (cross-validated)", fontsize=11); ax[0].set_xlabel("Accuracy"); ax[0].set_ylabel("Subgroup")
ax[1].barh(lab[::-1], (fair.share_predicted_majority - fair.share_actually_majority)[::-1] * 100, color=PAL[3]); ax[1].axvline(0, color="k")
ax[1].set_title("Figure 8b — Over- (+) or under- (−) prediction of 'majority' vs reality", fontsize=11); ax[1].set_xlabel("Percentage points"); ax[1].set_ylabel("Subgroup")
save_fig("07_subgroup_fairness.png")
gap = fair.groupby("variable").accuracy.agg(lambda s: s.max() - s.min()).round(3); print("Largest accuracy gap within each variable:", gap.to_dict())
""")
md(r"""
INTERP_FAIRNESS

## 12. Interpreting the model for stakeholders
INTERP_STAKEHOLDERS

## 13. Deployment with FastAPI (Task 8)
`app/main.py` loads the saved pipeline and exposes `GET /health`, `GET /model-info` (features, allowed values, metrics, disclaimer) and `POST /predict`.

**Input:** 23 survey-based fields (age, industry, occupation, household, Metro/Regional, tenure, organisation size, manager flag, current remote shares, hybrid and attendance arrangements, policy and support statements on a 1 – 5 scale). **Validation:** age 18 – 90; percentages 0 – 100; Likert 1 – 5; categories must match the survey's exact wording (checked against the list stored with the model); attendance and hybrid fields must be logically consistent (for example a required attendance share above 0 only when the policy is "Yes"); every field is required. Invalid input returns **HTTP 422 with a clear message and no prediction**. **Response:** the predicted class and label, the probability of each class, the confidence, warnings (low confidence, aggregate-use-only) and a disclaimer.
""")
code(r"""
from fastapi.testclient import TestClient
from app.main import app
from scripts.make_example_request import examples
EX = examples()
with TestClient(app) as client:
    rows = []
    for name, payload in EX.items():
        r = client.post("/predict", json=payload).json(); rows.append({"synthetic profile": name, "predicted": r["predicted_class"], **{f"P({k})": v for k, v in r["probabilities"].items()}, "confidence": r["confidence"]})
    display(pd.DataFrame(rows))
    bad = json.loads(json.dumps(EX["mostly_remote_profile"])); bad["org_encouraged"] = 6; bad["industry"] = "Space Mining"
    r2 = client.post("/predict", json=bad); print("INVALID request -> HTTP", r2.status_code); print(json.dumps(r2.json(), indent=2)[:900])
""")
md(r"""
The three profiles are **synthetic** (not real respondents). Thirty-five automated tests (`pytest tests`) check the target boundaries, the leakage exclusions, API predictions, agreement between the API and the model called directly, sensible behaviour of contrasting profiles, and twenty kinds of invalid input; all pass. A transcript from a live server is in `docs/api_evidence.txt`.

## 14. Limitations, practical implications and recommendations
**Limitations**
* **Modest predictive power.** The model beats guessing by a wide margin but only slightly beats a simple rule based on current remote working; most of the signal is what people already do.
* **Self-reported, single-wave survey.** Answers are opinions at one time; the sample is not shown to be representative; the model describes association, not what *causes* a preference.
* **The 2020 survey is a different sample and instrument** and was not used for modelling, so nothing here says how individual preferences changed.
* **Small minority class and small test set.** Only 38 test respondents prefer no or minimal remote working, so class-level numbers are uncertain.
* **Subgroup checks use small groups,** and absence of a large gap is not proof of fairness.
* **Attitude questions would add accuracy** (feature set C) but largely restate the preference, so they are not used.

**Recommendations**
1. **Use the model for aggregate planning only** (for example, estimating the share of a workforce likely to want mostly-remote arrangements), never to make decisions about an individual employee.
2. **Combine it with the simple rule.** Current remote share is the strongest signal, so the cheapest estimate is already informative; the model adds a modest improvement and class probabilities.
3. **Ask the question directly where decisions matter.** A short preference question is more accurate and more respectful than inferring a person's wishes.
4. **Monitor and refresh.** Preferences move over time; re-train on new survey waves and compare against the rule baseline each time.
5. **Next steps:** collect a larger, representative sample, consider an ordinal model that respects the class order, and test calibration of the probabilities.
""")
nb["cells"] = cells
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
from pathlib import Path
OUT = Path(__file__).resolve().parents[1] / "notebooks" / "Remote_Work_Preference_Pipeline.ipynb"
nbf.write(nb, str(OUT)); print("notebook written", len(cells))
