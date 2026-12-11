"""Train, compare and track remote-working-preference classifiers with MLflow.

Run from the project root:   python src/train.py --reset   (needs data/raw/2021_rws.csv; --reset starts the MLflow store from scratch)
Outputs: MLflow runs (mlflow.db + mlartifacts/), models/remote_pref_model.joblib, models/model_card.json, reports/*.json|csv

Design
  * 2021 survey, n = 1,512, target = 3 ordered classes (see src/data_prep.py). Stratified 80/20 split (random_state 42).
  * Baselines: most frequent class, and a rule "people prefer what they already do" (current remote share mapped to the classes).
  * Feature-set ablation (A profile, B + remote-work experience & employer policy, C + attitudes) with default models.
  * Tuning on feature set B (the realistic scenario) by 5-fold stratified CV on the TRAINING split only, scored by macro F1.
  * Final: best of each family refitted on the training split and scored ONCE on the test split; the best CV model is deployed.
"""
import argparse, json, platform, sqlite3, sys, warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import xgboost as xgb
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data_prep import (TARGET_CLASSES, TARGET_LABELS, FEATURE_SETS, EXCLUDED, build_model_table, feature_lists, load_2021)   # noqa: E402
from src.metrics import evaluate_classifier                                                                                       # noqa: E402

warnings.filterwarnings("ignore")
SEED = 42
FAMILIES = ["logreg", "tree", "rf", "xgb"]
FAMILY_NAMES = {"logreg": "Logistic regression", "tree": "Decision tree", "rf": "Random forest", "xgb": "XGBoost"}
SPACES = {
    "logreg": {"C": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]},
    "tree": {"max_depth": [3, 4, 5, 6, 8], "min_samples_leaf": [5, 10, 20, 40], "criterion": ["gini", "entropy"], "ccp_alpha": [0.0, 0.001, 0.005]},
    "rf": {"n_estimators": [200, 400], "max_depth": [6, 10, None], "min_samples_leaf": [1, 3, 5, 10], "max_features": ["sqrt", 0.3, 0.5]},
    "xgb": {"n_estimators": [150, 300, 500], "max_depth": [2, 3, 4, 5], "learning_rate": [0.02, 0.05, 0.1], "subsample": [0.7, 0.9],
            "colsample_bytree": [0.5, 0.7, 0.9], "min_child_weight": [1, 3, 5], "reg_lambda": [1.0, 5.0, 10.0]}}
N_TRIALS = {"logreg": 6, "tree": 10, "rf": 12, "xgb": 15}
DEFAULTS = {"logreg": {"C": 0.3}, "tree": {"max_depth": 5, "min_samples_leaf": 15}, "rf": {"n_estimators": 400, "min_samples_leaf": 3},
            "xgb": {"n_estimators": 250, "max_depth": 3, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.7}}


def make_pipeline(family, fs_name, params=None):
    num, cat = feature_lists(fs_name)
    pre = ColumnTransformer([("num", StandardScaler() if family == "logreg" else "passthrough", num),
                             ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=15), cat)])
    p = dict(params or {})
    if family == "logreg":
        m = LogisticRegression(max_iter=5000, class_weight="balanced", **p)
    elif family == "tree":
        m = DecisionTreeClassifier(class_weight="balanced", random_state=SEED, **p)
    elif family == "rf":
        m = RandomForestClassifier(n_jobs=-1, class_weight="balanced_subsample", random_state=SEED, **p)
    else:
        m = XGBClassifier(objective="multi:softprob", random_state=SEED, n_jobs=4, tree_method="hist", **p)
    return Pipeline([("prep", pre), ("model", m)])


def fit_pipeline(pipe, X, y):
    if isinstance(pipe.named_steps["model"], XGBClassifier):          # class imbalance for XGBoost via balanced sample weights
        pipe.fit(X, y, model__sample_weight=compute_sample_weight("balanced", y))
    else:
        pipe.fit(X, y)
    return pipe


def cv_scores(pipe, X, y, cv):
    fit_params = {"model__sample_weight": compute_sample_weight("balanced", y)} if isinstance(pipe.named_steps["model"], XGBClassifier) else None
    s = cross_validate(pipe, X, y, cv=cv, scoring={"accuracy": "accuracy", "f1_macro": "f1_macro", "balanced_accuracy": "balanced_accuracy", "roc_auc": "roc_auc_ovr"},
                       params=fit_params, n_jobs=1)
    return {k: float(np.mean(s[f"test_{k}"])) for k in ("accuracy", "f1_macro", "balanced_accuracy", "roc_auc")} | {f"{k}_sd": float(np.std(s[f"test_{k}"])) for k in ("accuracy", "f1_macro")}


def log_metrics(prefix, m):
    for k, v in m.items():
        if v is not None and np.isfinite(v):
            mlflow.log_metric(f"{prefix}_{k}", v)


def make_portable(db_path: Path, root: Path):
    prefix = f"file://{root.as_posix()}/"
    con = sqlite3.connect(db_path)
    for table, col in [("experiments", "artifact_location"), ("runs", "artifact_uri"), ("logged_models", "artifact_location")]:
        con.execute(f"UPDATE {table} SET {col} = REPLACE({col}, ?, '') WHERE {col} LIKE ?", (prefix, prefix + "%"))
    con.commit(); con.close()


def run_experiments(tracking_uri=None, experiment="remote-work-preference-2021", write_outputs=True):
    tracking_uri = tracking_uri or f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)
    if mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(experiment, artifact_location=(ROOT / "mlartifacts").as_uri())
    mlflow.set_experiment(experiment)

    table = build_model_table(load_2021())
    y_all = table["target"].map({c: i for i, c in enumerate(TARGET_CLASSES)}).values
    X_all = table.drop(columns="target")
    tr_idx, te_idx = train_test_split(np.arange(len(table)), test_size=0.2, stratify=y_all, random_state=SEED)
    Xtr, Xte, ytr, yte = X_all.iloc[tr_idx], X_all.iloc[te_idx], y_all[tr_idx], y_all[te_idx]
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    print(f"n={len(table)} | train {len(ytr)} {np.bincount(ytr).tolist()} | test {len(yte)} {np.bincount(yte).tolist()}")
    R = {"n": int(len(table)), "class_counts_all": np.bincount(y_all).tolist(), "train": np.bincount(ytr).tolist(), "test": np.bincount(yte).tolist(), "runs": {}}
    tags = lambda kind: {"run_kind": kind, "target": "preferred remote share after COVID (3 classes)"}

    # ---- baselines (nothing is fitted on the test split)
    maj = int(np.bincount(ytr).argmax())
    rule_pred = lambda X: pd.cut(X["remote_share_2021"], bins=[-1, 9.99, 50.01, 100.01], labels=[0, 1, 2]).astype(int).values
    for name, fn in [("baseline_most_frequent_class", lambda X: np.full(len(X), maj)), ("baseline_rule_prefer_what_you_do", rule_pred)]:
        with mlflow.start_run(run_name=name):
            mlflow.set_tags(tags("baseline")); mlflow.log_param("rule", "predict the most frequent training class" if "frequent" in name else "preferred class = class of the current remote share (2021)")
            mtr, mte = evaluate_classifier(ytr, fn(Xtr)), evaluate_classifier(yte, fn(Xte))
            log_metrics("train", mtr); log_metrics("test", mte); R["runs"][name] = {"train": mtr, "test": mte}

    # ---- feature-set ablation with default settings
    abl = {}
    for fs in FEATURE_SETS:
        for fam in FAMILIES:
            with mlflow.start_run(run_name=f"ablation_{fs}_{fam}"):
                mlflow.set_tags({**tags("feature-set-ablation"), "feature_set": fs, "model_family": fam}); mlflow.log_params({**DEFAULTS[fam], "feature_set": fs, "model_family": fam})
                s = cv_scores(make_pipeline(fam, fs, DEFAULTS[fam]), Xtr, ytr, cv); log_metrics("cv", s); abl[f"{fs}|{fam}"] = s
    R["ablation"] = abl
    print("ablation macro-F1 (CV):", {k: round(v["f1_macro"], 3) for k, v in abl.items() if k.startswith("B_")})

    # ---- tuning on feature set B (profile + remote-work experience + employer policy)
    FS = "B_profile_experience"
    rng = np.random.default_rng(SEED)
    best_by_family, trials = {}, []
    for fam in FAMILIES:
        for i in range(N_TRIALS[fam]):
            params = {k: v[int(rng.integers(len(v)))] for k, v in SPACES[fam].items()}
            with mlflow.start_run(run_name=f"tune_{fam}_{i:02d}"):
                mlflow.set_tags({**tags("tuning"), "feature_set": FS, "model_family": fam}); mlflow.log_params({**{k: str(v) for k, v in params.items()}, "feature_set": FS, "model_family": fam})
                s = cv_scores(make_pipeline(fam, FS, params), Xtr, ytr, cv); log_metrics("cv", s)
            rec = {"family": fam, "run": f"tune_{fam}_{i:02d}", "params": params, "cv": s}; trials.append(rec)
            if fam not in best_by_family or s["f1_macro"] > best_by_family[fam]["cv"]["f1_macro"]:
                best_by_family[fam] = rec
    R["tuning_best"] = {fam: {"run": r["run"], "params": r["params"], "cv": r["cv"]} for fam, r in best_by_family.items()}
    R["trial_scores"] = [{"family": t["family"], "run": t["run"], "cv_f1_macro": t["cv"]["f1_macro"], "cv_accuracy": t["cv"]["accuracy"]} for t in trials]
    selected_fam = max(best_by_family, key=lambda f: best_by_family[f]["cv"]["f1_macro"])
    R["selected_family"] = selected_fam
    print("best CV macro-F1 by family:", {f: round(r["cv"]["f1_macro"], 3) for f, r in best_by_family.items()}, "-> selected", selected_fam)

    # ---- final evaluation on the held-out test split: best of each family, scored once
    finals = {}
    for fam, rec in best_by_family.items():
        pipe = fit_pipeline(make_pipeline(fam, FS, rec["params"]), Xtr, ytr)
        proba = pipe.predict_proba(Xte); pred = proba.argmax(1)
        finals[fam] = {"pipe": pipe, "proba": proba, "pred": pred, "metrics": evaluate_classifier(yte, pred, proba)}
        is_sel = fam == selected_fam
        with mlflow.start_run(run_name=f"final_{fam}" + ("_SELECTED" if is_sel else "")) as run:
            mlflow.set_tags({**tags("final-test-evaluation"), "feature_set": FS, "model_family": fam, "best": "true" if is_sel else "false", "selected_from": rec["run"]})
            mlflow.log_params({**{k: str(v) for k, v in rec["params"].items()}, "feature_set": FS, "model_family": fam, "fit_on": "training split (80%)"})
            log_metrics("cv", rec["cv"]); log_metrics("test", finals[fam]["metrics"])
            cm = confusion_matrix(yte, pred, labels=[0, 1, 2])
            fig, ax = plt.subplots(figsize=(5.5, 4.5)); ConfusionMatrixDisplay(cm, display_labels=["none/minimal", "some", "majority"]).plot(ax=ax, cmap="Blues", colorbar=False)
            ax.set_title(f"Confusion matrix (test): {FAMILY_NAMES[fam]}"); mlflow.log_figure(fig, "confusion_matrix.png"); plt.close(fig)
            mlflow.log_dict({"classes": TARGET_CLASSES, "features": FEATURE_SETS[FS]}, "model_spec.json")
            if is_sel:
                sig = infer_signature(Xte[feature_lists(FS)[0] + feature_lists(FS)[1]].head(5), pred[:5])
                mlflow.sklearn.log_model(pipe, name="model", signature=sig, serialization_format="cloudpickle")
                R["final_run_id"] = run.info.run_id
        R["runs"][f"final_{fam}"] = {"cv": rec["cv"], "test": finals[fam]["metrics"], "confusion_matrix": confusion_matrix(yte, pred, labels=[0, 1, 2]).tolist()}
    sel = finals[selected_fam]

    # ---- permutation importance (selected model, test split)
    num, cat = feature_lists(FS)
    pi = permutation_importance(sel["pipe"], Xte[num + cat], yte, scoring="f1_macro", n_repeats=30, random_state=SEED, n_jobs=1)
    imp = pd.DataFrame({"feature": num + cat, "importance": pi.importances_mean, "sd": pi.importances_std}).sort_values("importance", ascending=False)
    R["importance"] = imp.round(4).to_dict("records")

    summary = [{"model": "Baseline: most frequent class", **R["runs"]["baseline_most_frequent_class"]["test"]}, {"model": "Baseline: rule 'prefer what you do'", **R["runs"]["baseline_rule_prefer_what_you_do"]["test"]}]
    summary += [{"model": FAMILY_NAMES[f] + (" (selected)" if f == selected_fam else ""), **R["runs"][f"final_{f}"]["test"]} for f in FAMILIES]
    sdf = pd.DataFrame(summary).round(4)
    R["test_summary"] = sdf.to_dict("records")

    if write_outputs:
        (ROOT / "models").mkdir(exist_ok=True); (ROOT / "reports").mkdir(exist_ok=True); (ROOT / "data" / "processed").mkdir(parents=True, exist_ok=True)
        joblib.dump(sel["pipe"], ROOT / "models" / "remote_pref_model.joblib")
        trn = table.iloc[tr_idx]
        card = {"model_name": "remote_pref_classifier", "version": "1.0.0", "family": FAMILY_NAMES[selected_fam], "feature_set": FS, "classes": TARGET_CLASSES, "class_labels": TARGET_LABELS,
                "task": "predict preferred post-COVID remote-working share (3 ordered classes) from profile, current remote-working experience and employer policy",
                "target_definition": {"none_or_minimal": "prefer not to work remotely, or under 10% of time", "some": "10% up to and including 50% of time", "majority": "more than half (60% to 100%)"},
                "features": {"numeric": feature_lists(FS)[0], "categorical": feature_lists(FS)[1]}, "excluded_columns": EXCLUDED,
                "allowed_categories": {c: sorted(trn[c].unique().tolist()) for c in feature_lists(FS)[1]},
                "numeric_ranges": {c: [float(trn[c].min()), float(trn[c].max())] for c in feature_lists(FS)[0]},
                "params": {k: str(v) for k, v in best_by_family[selected_fam]["params"].items()},
                "cv_metrics_train_split": best_by_family[selected_fam]["cv"], "test_metrics": sel["metrics"],
                "baseline_test_metrics": {"most_frequent": R["runs"]["baseline_most_frequent_class"]["test"], "rule_prefer_what_you_do": R["runs"]["baseline_rule_prefer_what_you_do"]["test"]},
                "n_train": int(len(ytr)), "n_test": int(len(yte)), "survey": "Remote Working Survey 2021 (self-reported; not nationally representative)",
                "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "libraries": {"python": platform.python_version(), "xgboost": xgb.__version__, "mlflow": mlflow.__version__, "pandas": pd.__version__},
                "mlflow_run_id": R["final_run_id"], "mlflow_experiment": experiment,
                "disclaimer": "Aggregate planning aid based on self-reported survey answers. Do not use it to make decisions about individual employees. Predictions show association, not cause."}
        json.dump(card, open(ROOT / "models" / "model_card.json", "w"), indent=2)
        pd.DataFrame({"actual": [TARGET_CLASSES[i] for i in yte], "predicted": [TARGET_CLASSES[i] for i in sel["pred"]],
                      **{f"p_{c}": sel["proba"][:, i].round(4) for i, c in enumerate(TARGET_CLASSES)}}).to_csv(ROOT / "data" / "processed" / "test_predictions.csv", index=False)
        sdf.to_csv(ROOT / "reports" / "test_metrics_summary.csv", index=False)
        json.dump(R, open(ROOT / "reports" / "experiment_results.json", "w"), indent=2, default=str)
        mlflow.search_runs(experiment_names=[experiment], order_by=["start_time ASC"]).to_csv(ROOT / "reports" / "mlflow_runs_export.csv", index=False)
    if tracking_uri == f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}":
        make_portable(ROOT / "mlflow.db", ROOT)
    return R


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--tracking-uri", default=None)
    ap.add_argument("--reset", action="store_true", help="delete mlflow.db and mlartifacts/ first, so a rerun does not add a second copy of every run")
    a = ap.parse_args()
    if a.reset:
        import shutil
        (ROOT / "mlflow.db").unlink(missing_ok=True); shutil.rmtree(ROOT / "mlartifacts", ignore_errors=True)
        print("reset: removed mlflow.db and mlartifacts/")
    r = run_experiments(a.tracking_uri)
    print(pd.DataFrame(r["test_summary"])[["model", "accuracy", "balanced_accuracy", "f1_macro", "roc_auc_ovr_macro", "quadratic_kappa"]].to_string(index=False))
