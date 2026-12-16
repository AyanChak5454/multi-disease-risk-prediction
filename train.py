"""
train.py - train, compare and save the models for every disease.

For each disease:
  1. Load the clean data (data_prep.load_clean).
  2. Split 80% train / 20% test, keeping the same disease rate in both (stratified).
     (If a dataset had several rows per person, the split would be done by
     person instead, so no one appears in both train and test.)
  3. Train three models: Logistic Regression (simple baseline), Random Forest
     and XGBoost. Each is a Pipeline so missing-value filling and scaling are
     learned from the training rows only.
  4. Score each model with 5-fold cross-validation on the training set, then
     once on the untouched test set.
  5. Pick the model with the best mean cross-validated ROC-AUC, save every
     model to models/, and write plots + tables to reports/.

Run:  python -m src.train              (all diseases)
      python -m src.train heart        (one disease)
"""
import json
import sys
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import (StratifiedGroupKFold, StratifiedKFold, cross_val_score,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.config import (DISEASES, FIG_DIR, MODEL_DIR, RANDOM_STATE, REPORT_DIR, TEST_SIZE,
                        feature_labels, feature_names)
from src.data_prep import load_clean
from src.explain import explain

MODEL_NAMES = ["Logistic Regression", "Random Forest", "XGBoost"]


def build_models(y_train, big):
    """Return {name: Pipeline}. `big` = large dataset, so keep trees smaller."""
    neg, pos = np.bincount(y_train)
    imputer = lambda: SimpleImputer(strategy="median")
    return {
        "Logistic Regression": Pipeline([
            ("impute", imputer()),
            ("scale", StandardScaler()),
            ("model", LogisticRegression(max_iter=2000, class_weight="balanced")),
        ]),
        "Random Forest": Pipeline([
            ("impute", imputer()),
            ("model", RandomForestClassifier(
                n_estimators=200 if big else 300,
                max_depth=12 if big else None,
                min_samples_leaf=20 if big else 1,
                class_weight="balanced", n_jobs=-1, random_state=RANDOM_STATE)),
        ]),
        "XGBoost": Pipeline([
            ("impute", imputer()),
            ("model", XGBClassifier(
                n_estimators=400 if big else 300, learning_rate=0.05,
                max_depth=5 if big else 3, subsample=0.8, colsample_bytree=0.8,
                scale_pos_weight=neg / pos, eval_metric="logloss",
                n_jobs=-1, random_state=RANDOM_STATE)),
        ]),
    }


def test_metrics(pipe, X_test, y_test):
    proba = pipe.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return {
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred),
        "f1": f1_score(y_test, pred),
        "roc_auc": roc_auc_score(y_test, proba),
        "pr_auc": average_precision_score(y_test, proba),
    }


def train_disease(disease):
    cfg = DISEASES[disease]
    print(f"\n=== {cfg['title']} ===")
    X, y, groups = load_clean(disease, with_groups=True)
    if groups is None:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        cv_groups = None
    else:
        # Several rows per person: split by PERSON, so the model is always tested
        # on people it has never heard. One of 5 folds (~20%) becomes the test set.
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        train_idx, test_idx = next(splitter.split(X, y, groups))
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        cv_groups = groups.iloc[train_idx]
        print(f"  grouped split: {groups.iloc[train_idx].nunique()} people train, "
              f"{groups.iloc[test_idx].nunique()} people test")
    big = len(X) > 50_000

    rows, fitted = [], {}
    for name, pipe in build_models(y_train, big).items():
        t0 = time.time()
        cv_auc = cross_val_score(pipe, X_train, y_train, groups=cv_groups, cv=cv,
                                 scoring="roc_auc", n_jobs=1)
        pipe.fit(X_train, y_train)
        m = test_metrics(pipe, X_test, y_test)
        rows.append({"disease": disease, "model": name,
                     "cv_roc_auc_mean": cv_auc.mean(), "cv_roc_auc_std": cv_auc.std(), **m})
        fitted[name] = pipe
        print(f"  {name:<20} CV AUC {cv_auc.mean():.3f} ± {cv_auc.std():.3f} | "
              f"test AUC {m['roc_auc']:.3f}  F1 {m['f1']:.3f}  ({time.time()-t0:.0f}s)")

    results = pd.DataFrame(rows)
    best_name = results.sort_values("cv_roc_auc_mean", ascending=False).iloc[0]["model"]
    print(f"  -> best model: {best_name}")

    # Background sample for SHAP: training rows after imputation (and scaling).
    bg_raw = X_train.sample(min(200, len(X_train)), random_state=RANDOM_STATE)
    for name, pipe in fitted.items():
        n_bg = 100 if name == "Random Forest" else 200
        bundle = {
            "disease": disease,
            "model_name": name,
            "pipeline": pipe,
            "features": feature_names(disease),
            "feature_labels": feature_labels(disease),
            "background": pipe[:-1].transform(bg_raw.iloc[:n_bg]),
            "metrics": results.set_index("model").loc[name].drop("disease").to_dict(),
            "is_best": name == best_name,
            "train_rows": len(X_train),
            "test_rows": len(X_test),
            "positive_rate": float(y.mean()),
        }
        slug = name.lower().replace(" ", "_")
        joblib.dump(bundle, MODEL_DIR / f"{disease}__{slug}.joblib", compress=3)

    make_figures(disease, fitted, best_name, X_test, y_test)
    return results, best_name


def make_figures(disease, fitted, best_name, X_test, y_test):
    title = DISEASES[disease]["title"]

    # ROC curves for all three models on the test set
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for name, pipe in fitted.items():
        RocCurveDisplay.from_estimator(pipe, X_test, y_test, name=name, ax=ax)
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1)
    ax.set_title(f"{title}: ROC curves (test set)")
    fig.tight_layout(); fig.savefig(FIG_DIR / f"{disease}_roc.png", dpi=120); plt.close(fig)

    # Confusion matrix for the best model
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_estimator(fitted[best_name], X_test, y_test,
                                          display_labels=["No disease", "Disease"],
                                          cmap="Blues", ax=ax, colorbar=False)
    ax.set_title(f"{title}: {best_name}")
    fig.tight_layout(); fig.savefig(FIG_DIR / f"{disease}_confusion.png", dpi=120); plt.close(fig)

    # SHAP global explanations for the best model (on up to 500 test rows)
    bundle = joblib.load(MODEL_DIR / f"{disease}__{best_name.lower().replace(' ', '_')}.joblib")
    sample = X_test.sample(min(500, len(X_test)), random_state=RANDOM_STATE)
    expl = explain(bundle, sample)
    plt.figure()
    shap.plots.beeswarm(expl, max_display=12, show=False)
    plt.title(f"{title}: how each feature moves risk ({best_name})")
    plt.tight_layout(); plt.savefig(FIG_DIR / f"{disease}_shap_beeswarm.png", dpi=120, bbox_inches="tight"); plt.close("all")
    plt.figure()
    shap.plots.bar(expl, max_display=12, show=False)
    plt.title(f"{title}: average feature importance ({best_name})")
    plt.tight_layout(); plt.savefig(FIG_DIR / f"{disease}_shap_bar.png", dpi=120, bbox_inches="tight"); plt.close("all")


def main(diseases):
    for d in (MODEL_DIR, REPORT_DIR, FIG_DIR):
        d.mkdir(parents=True, exist_ok=True)
    all_results, best = [], {}
    for d in diseases:
        res, best_name = train_disease(d)
        all_results.append(res)
        best[d] = best_name

    path = REPORT_DIR / "metrics.csv"
    new = pd.concat(all_results)
    if path.exists() and set(diseases) != set(DISEASES):
        old = pd.read_csv(path)
        new = pd.concat([old[~old.disease.isin(diseases)], new])
    new = new.round(4)
    new.to_csv(path, index=False)

    best_path = MODEL_DIR / "best_models.json"
    saved = json.loads(best_path.read_text()) if best_path.exists() else {}
    saved.update(best)
    best_path.write_text(json.dumps(saved, indent=2))
    print("\nSaved metrics to", path)


if __name__ == "__main__":
    main(sys.argv[1:] or list(DISEASES))
