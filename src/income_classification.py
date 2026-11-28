"""Income classification on the UCI Adult dataset: is annual income > $50K?

What this script does (all numbers are written to results/, nothing is hand-copied):
  1. Loads the Adult data from OpenML (the UCI Adult dataset, ~48,842 rows).
  2. Holds out a stratified 20% TEST set that is touched only once, at the end.
  3. Compares models on the same split:
       - majority-class baseline (always "<=50K")   <- the number any model must beat
       - logistic regression (simple, interpretable baseline)
       - random forest
       - random forest with class_weight="balanced"
       - random forest + decision threshold tuned on the TRAINING data only (out-of-fold)
  4. Reports accuracy, precision / recall / F1 for the >50K class, ROC-AUC and PR-AUC.
     Accuracy alone is misleading here: ~76% of rows are "<=50K".
  5. Permutation importance on the test set, by original feature (not one-hot columns).

Usage:
    pip install -r requirements.txt
    python src/income_classification.py

Outputs: results/income_metrics.csv, results/income_importance.csv, results/income_report.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
RES = Path(__file__).resolve().parents[1] / "results"


def load():
    d = fetch_openml("adult", version=2, as_frame=True, parser="auto")
    X, y = d.data.copy(), d.target.astype(str).str.strip()
    for c in X.select_dtypes(exclude="number").columns:          # category dtype -> plain object, NaN for missing
        X[c] = X[c].astype(object).where(X[c].notna(), np.nan)
    y = (y == ">50K").astype(int)              # 1 = income above 50K
    return X, y


def make_pipe(X, model):
    num = X.select_dtypes("number").columns.tolist()
    cat = [c for c in X.columns if c not in num]
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="missing")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat)])
    return Pipeline([("pre", pre), ("model", model)])


def metrics(name, y_true, proba, thr=0.5):
    pred = (proba >= thr).astype(int)
    return {"model": name, "threshold": round(float(thr), 3),
            "accuracy": accuracy_score(y_true, pred),
            "precision_>50K": precision_score(y_true, pred, zero_division=0),
            "recall_>50K": recall_score(y_true, pred),
            "f1_>50K": f1_score(y_true, pred),
            "roc_auc": roc_auc_score(y_true, proba), "pr_auc": average_precision_score(y_true, proba)}


def main():
    RES.mkdir(exist_ok=True)
    X, y = load()
    print(f"{len(X):,} rows, {X.shape[1]} features, share >50K = {y.mean():.1%}")
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)

    models = {
        "Majority baseline": DummyClassifier(strategy="most_frequent"),
        "Logistic regression": LogisticRegression(max_iter=1000),
        "Random forest": RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1),
        "Random forest, balanced classes": RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                                                  random_state=SEED, n_jobs=-1),
    }
    rows, probas, fitted = [], {}, {}
    for name, m in models.items():
        pipe = make_pipe(Xtr, m).fit(Xtr, ytr)
        p = pipe.predict_proba(Xte)[:, 1]
        probas[name], fitted[name] = p, pipe
        rows.append(metrics(name, yte, p))
        print("done:", name)

    # Threshold chosen on TRAINING data only (5-fold out-of-fold probabilities), then applied once to test.
    base = "Random forest"
    oof = cross_val_predict(make_pipe(Xtr, models[base]), Xtr, ytr, method="predict_proba",
                            cv=StratifiedKFold(5, shuffle=True, random_state=SEED))[:, 1]
    pr, rc, th = precision_recall_curve(ytr, oof)
    f1 = 2 * pr[:-1] * rc[:-1] / np.clip(pr[:-1] + rc[:-1], 1e-9, None)
    thr = float(th[int(np.argmax(f1))])
    name = f"Random forest, threshold {thr:.2f} (tuned on train)"
    rows.append(metrics(name, yte, probas[base], thr))
    print(f"tuned threshold (train, out-of-fold): {thr:.3f}")

    df = pd.DataFrame(rows)
    df.round(3).to_csv(RES / "income_metrics.csv", index=False)
    pd.set_option("display.width", 200)
    print("\n", df.round(3).to_string(index=False))

    # permutation importance on the test set, by original feature
    best = fitted["Random forest, balanced classes"]
    imp = permutation_importance(best, Xte, yte, scoring="roc_auc", n_repeats=5, random_state=SEED, n_jobs=-1)
    idf = (pd.DataFrame({"feature": Xte.columns, "auc_drop": imp.importances_mean, "std": imp.importances_std})
           .sort_values("auc_drop", ascending=False))
    idf.round(4).to_csv(RES / "income_importance.csv", index=False)
    print("\nTop features (drop in test ROC-AUC when shuffled):")
    print(idf.head(8).round(4).to_string(index=False))

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for n in ["Logistic regression", "Random forest", "Random forest, balanced classes"]:
        p_, r_, _ = precision_recall_curve(yte, probas[n]); ax[0].plot(r_, p_, label=n)
    ax[0].axhline(yte.mean(), color="grey", ls="--", label="Majority baseline precision")
    ax[0].set(xlabel="Recall (>50K)", ylabel="Precision (>50K)", title="Precision-recall on held-out test set"); ax[0].legend(fontsize=8)
    top = idf.head(8).iloc[::-1]
    ax[1].barh(top.feature, top.auc_drop); ax[1].set(xlabel="Drop in test ROC-AUC", title="Permutation importance (top 8)")
    fig.tight_layout(); fig.savefig(RES / "income_report.png", dpi=150)
    print("\nWrote results/income_metrics.csv, income_importance.csv, income_report.png")


if __name__ == "__main__":
    sys.exit(main())
