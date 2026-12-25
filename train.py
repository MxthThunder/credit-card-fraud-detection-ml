"""Train and evaluate the fraud model.

    python train.py                      # uses data/creditcard.csv
    python train.py --data path/to.csv

Design choices that matter for this dataset (0.17% fraud):
  * Duplicates are dropped before splitting, so copies can't sit in both sets.
  * Scaling and SMOTE live inside the pipeline, so they only ever see training folds.
  * Models are compared by PR-AUC with 5-fold stratified cross-validation.
  * The decision threshold is picked from out-of-fold predictions, never the test set.
  * The 20% test set is used once, at the end.
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
SEED = 42


def load_data(path):
    df = pd.read_csv(path)
    missing = set(FEATURES + ["Class"]) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    df = df.drop_duplicates()
    return df[FEATURES].to_numpy(dtype=np.float64), df["Class"].to_numpy(dtype=int)


def build_pipeline(classifier, smote_ratio=0.1):
    """Scale Time and Amount (V1-V28 are already PCA output), oversample, classify."""
    scale = ColumnTransformer([("scale", StandardScaler(), [0, len(FEATURES) - 1])],
                              remainder="passthrough")
    return Pipeline([("scale", scale),
                     ("smote", SMOTE(sampling_strategy=smote_ratio, random_state=SEED)),
                     ("model", classifier)])


def candidates():
    return {
        "Logistic Regression": build_pipeline(LogisticRegression(max_iter=1000, C=0.01)),
        "Random Forest": build_pipeline(RandomForestClassifier(
            n_estimators=100, max_depth=14, min_samples_leaf=2, max_features="sqrt",
            n_jobs=-1, random_state=SEED)),
    }


def best_f1_threshold(y_true, scores):
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[int(np.argmax(f1))])


def cross_validate(pipeline, X, y, folds=5):
    oof, pr, roc = np.zeros(len(y)), [], []
    for train, valid in StratifiedKFold(folds, shuffle=True, random_state=SEED).split(X, y):
        pipeline.fit(X[train], y[train])
        oof[valid] = pipeline.predict_proba(X[valid])[:, 1]
        pr.append(average_precision_score(y[valid], oof[valid]))
        roc.append(roc_auc_score(y[valid], oof[valid]))
    summary = {"pr_auc_mean": float(np.mean(pr)), "pr_auc_std": float(np.std(pr)),
               "roc_auc_mean": float(np.mean(roc)), "roc_auc_std": float(np.std(roc))}
    return summary, oof


def score(y_true, scores, threshold):
    predicted = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predicted).ravel()
    return {"precision": float(precision_score(y_true, predicted)),
            "recall": float(recall_score(y_true, predicted)),
            "f1": float(f1_score(y_true, predicted)),
            "pr_auc": float(average_precision_score(y_true, scores)),
            "roc_auc": float(roc_auc_score(y_true, scores)),
            "true_positives": int(tp), "false_positives": int(fp),
            "false_negatives": int(fn), "true_negatives": int(tn)}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data/creditcard.csv")
    parser.add_argument("--out", default="models")
    args = parser.parse_args()

    X, y = load_data(args.data)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)
    print(f"{len(y):,} rows after removing duplicates, {y.sum()} fraud ({y.mean():.3%})")

    cv, oof = {}, {}
    for name, pipeline in candidates().items():
        cv[name], oof[name] = cross_validate(pipeline, X_train, y_train)
        print(f"{name}: PR-AUC {cv[name]['pr_auc_mean']:.3f} +/- {cv[name]['pr_auc_std']:.3f}, "
              f"ROC-AUC {cv[name]['roc_auc_mean']:.3f}", flush=True)

    best = max(cv, key=lambda name: cv[name]["pr_auc_mean"])
    threshold = best_f1_threshold(y_train, oof[best])
    model = candidates()[best].fit(X_train, y_train)
    test = score(y_test, model.predict_proba(X_test)[:, 1], threshold)
    print(f"Best: {best}, threshold {threshold:.3f}\nTest: {json.dumps(test, indent=2)}")

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    joblib.dump({"pipeline": model, "threshold": threshold, "name": best},
                out / "fraud_model.joblib", compress=3)
    (out / "metrics.json").write_text(json.dumps({
        "rows": int(len(y)), "fraud_rows": int(y.sum()), "test_rows": int(len(y_test)),
        "best_model": best, "threshold": threshold,
        "cross_validation": cv, "test": test}, indent=2) + "\n")


if __name__ == "__main__":
    main()
