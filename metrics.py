import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, cohen_kappa_score, f1_score, precision_recall_fscore_support, roc_auc_score)

from src.data_prep import TARGET_CLASSES


def evaluate_classifier(y_true, y_pred, proba=None) -> dict:
    """Overall and per-class metrics for the three ordered classes (0 = none_or_minimal, 1 = some, 2 = majority)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1, 2], zero_division=0)
    m = {"accuracy": accuracy_score(y_true, y_pred), "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
         "precision_macro": float(p.mean()), "recall_macro": float(r.mean()), "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
         "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
         "quadratic_kappa": cohen_kappa_score(y_true, y_pred, weights="quadratic"),
         "adjacent_accuracy": float(np.mean(np.abs(y_true - y_pred) <= 1))}
    for i, c in enumerate(TARGET_CLASSES):
        m[f"precision_{c}"], m[f"recall_{c}"], m[f"f1_{c}"], m[f"support_{c}"] = float(p[i]), float(r[i]), float(f[i]), int(s[i])
    if proba is not None:
        m["roc_auc_ovr_macro"] = float(roc_auc_score(y_true, proba, multi_class="ovr", average="macro", labels=[0, 1, 2]))
    return {k: float(v) for k, v in m.items()}
