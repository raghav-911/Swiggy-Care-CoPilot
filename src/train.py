"""Train, compare, tune, and document Part B models."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV, StratifiedKFold,
                                     cross_validate, train_test_split)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

# Support both `python -m src.train` and `python src/train.py` from the repository root.
if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.segments import attach_segments, fit_segments
from src.predict import feature_matrix

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
MODELS = ROOT / "models"
DOCS = ROOT / "docs"
RANDOM_STATE = 42


def _metric_row(y_true: pd.Series, probability: np.ndarray, threshold: float = 0.5) -> dict[str, object]:
    prediction = (probability >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, prediction)),
        "precision": float(precision_score(y_true, prediction, zero_division=0)),
        "recall": float(recall_score(y_true, prediction, zero_division=0)),
        "f1": float(f1_score(y_true, prediction, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probability)),
        "confusion_matrix": confusion_matrix(y_true, prediction, labels=[0, 1]).tolist(),
    }


def _feature_matrix(orders: pd.DataFrame) -> pd.DataFrame:
    """Select predictors and one-hot encode segment and distance-band categories."""
    return feature_matrix(orders)


def train_models() -> dict[str, object]:
    """Run the complete Part B experiment and persist models, data, and report."""
    MODELS.mkdir(exist_ok=True)
    DOCS.mkdir(exist_ok=True)
    clean = pd.read_csv(DATA / "orders_clean.csv", parse_dates=["order_date"])
    engineered = pd.read_csv(DATA / "orders_features.csv", parse_dates=["order_date"])
    customer, profile, k_scores = fit_segments(clean, DATA)
    orders_model = attach_segments(engineered, customer)
    orders_model.to_csv(DATA / "orders_model.csv", index=False)

    x = _feature_matrix(orders_model)
    y = orders_model["refund_requested"].astype(int)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y,
    )
    split_counts = pd.DataFrame({"train": y_train.value_counts().sort_index(),
                                 "test": y_test.value_counts().sort_index()}).fillna(0).astype(int)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    logistic = make_pipeline(StandardScaler(), LogisticRegression(
        class_weight="balanced", max_iter=2_000, random_state=RANDOM_STATE))
    logistic.fit(x_train, y_train)
    logistic_cv = cross_validate(logistic, x_train, y_train, cv=cv, scoring="roc_auc",
                                 return_train_score=True, n_jobs=1)

    rf_search = GridSearchCV(
        RandomForestClassifier(class_weight="balanced", bootstrap=True,
                               oob_score=True, random_state=RANDOM_STATE, n_jobs=1),
        param_grid={"n_estimators": [60, 100, 140], "max_depth": [4, 8, None]},
        scoring="roc_auc", cv=cv, n_jobs=1,
        refit=True, return_train_score=True,
    )
    rf_search.fit(x_train, y_train)
    xgb_search = RandomizedSearchCV(
        XGBClassifier(objective="binary:logistic", eval_metric="logloss", n_jobs=1,
                      random_state=RANDOM_STATE),
        param_distributions={"n_estimators": [60, 100, 140], "max_depth": [2, 3, 4],
                             "learning_rate": [0.03, 0.07, 0.12], "subsample": [0.8, 1.0],
                             "colsample_bytree": [0.8, 1.0], "min_child_weight": [1, 3, 5]},
        n_iter=5, scoring="roc_auc", cv=cv, random_state=RANDOM_STATE, n_jobs=1,
        refit=True, return_train_score=True,
    )
    xgb_search.fit(x_train, y_train)

    rf_tuned, xgb_tuned = rf_search.best_estimator_, xgb_search.best_estimator_
    candidates = {"Logistic Regression (L2)": (logistic, float(logistic_cv["test_score"].mean()),
                                                float(logistic_cv["train_score"].mean())),
                  "Random Forest tuned": (rf_tuned, float(rf_search.best_score_),
                                          float(rf_search.cv_results_["mean_train_score"][rf_search.best_index_])),
                  "XGBoost tuned": (xgb_tuned, float(xgb_search.best_score_),
                                    float(xgb_search.cv_results_["mean_train_score"][xgb_search.best_index_]))}
    champion_name = max(candidates, key=lambda name: candidates[name][1])
    champion, champion_cv, champion_train_cv = candidates[champion_name]

    test_metrics = {}
    for name, estimator in (("Logistic Regression", logistic), ("Random Forest tuned", rf_tuned),
                            ("XGBoost tuned", xgb_tuned)):
        test_metrics[name] = _metric_row(y_test, estimator.predict_proba(x_test)[:, 1])

    # Fit separate L1/L2 models on the same training split for sparsity comparison.
    l1 = make_pipeline(StandardScaler(), LogisticRegression(l1_ratio=1.0, solver="liblinear",
                        class_weight="balanced", max_iter=2_000, random_state=RANDOM_STATE)).fit(x_train, y_train)
    l2 = logistic
    l1_coef = l1[-1].coef_[0]
    l2_coef = l2[-1].coef_[0]
    zero_indices = np.flatnonzero(np.isclose(l1_coef, 0.0, atol=1e-8)).tolist()
    removed_features = [x.columns[index] for index in zero_indices]
    l1_l2 = {"l1_zero_coefficients": len(removed_features), "l1_removed_features": removed_features,
             "l2_zero_coefficients": int(np.isclose(l2_coef, 0.0, atol=1e-8).sum())}

    rf_oob = RandomForestClassifier(n_estimators=240, max_depth=rf_search.best_params_["max_depth"],
                                    min_samples_leaf=1, class_weight="balanced", oob_score=True,
                                    bootstrap=True, random_state=RANDOM_STATE, n_jobs=1).fit(x_train, y_train)
    rf_importance = pd.Series(rf_tuned.feature_importances_, index=x.columns).sort_values(ascending=False)
    top_names = rf_importance.head(10).index
    perm = permutation_importance(rf_tuned, x_test, y_test, scoring="roc_auc", n_repeats=3,
                                  random_state=RANDOM_STATE, n_jobs=1)
    perm_series = pd.Series(perm.importances_mean, index=x.columns).loc[top_names].sort_values(ascending=False)

    champion_probability = champion.predict_proba(x_test)[:, 1]
    threshold_rows = []
    for threshold in (0.2, 0.3, 0.4, 0.5):
        predicted = champion_probability >= threshold
        tn, fp, fn, tp = confusion_matrix(y_test, predicted, labels=[0, 1]).ravel().tolist()
        threshold_rows.append({"threshold": threshold, "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
                               "total_cost_inr": fp * 15 + fn * 120,
                               "precision": float(precision_score(y_test, predicted, zero_division=0)),
                               "recall": float(recall_score(y_test, predicted, zero_division=0)),
                               "f1": float(f1_score(y_test, predicted, zero_division=0))})
    threshold_table = pd.DataFrame(threshold_rows)
    risk_threshold = float(threshold_table.sort_values(["total_cost_inr", "threshold"]).iloc[0]["threshold"])
    final_test_metrics = _metric_row(y_test, champion_probability, risk_threshold)

    tier_values = clean.loc[x_test.index, "city_tier"]
    metro = tier_values.eq("Metro")
    tier2 = tier_values.str.contains("Tier", case=False)
    fairness = {}
    for name, mask in (("Metro", metro), ("Tier-2", tier2)):
        yt = y_test.loc[mask]
        prob = champion_probability[mask.to_numpy()]
        pred = prob >= risk_threshold
        fairness[name] = {"sample_size": int(mask.sum()), "positive_cases": int(yt.sum()),
                          "predicted_risk_share": float(pred.mean()) if len(pred) else 0.0,
                          "recall": float(recall_score(yt, pred, zero_division=0)) if len(yt) else 0.0,
                          "precision": float(precision_score(yt, pred, zero_division=0)) if len(yt) else 0.0}
    fairness["absolute_gaps"] = {metric: abs(fairness["Metro"][metric] - fairness["Tier-2"][metric])
                                 for metric in ("predicted_risk_share", "recall", "precision")}

    # Version 1 is the regularized logistic baseline; version 2 is selected by training CV ROC AUC.
    for version, estimator in (("v1", logistic), ("v2", champion)):
        payload = {"estimator": estimator, "feature_columns": list(x.columns), "version": version,
                   "champion_name": champion_name if version == "v2" else "Logistic Regression (L2)"}
        joblib.dump(payload, MODELS / f"model_{version}.pkl")

    result = {"best_k": int(k_scores.attrs["best_k"]), "elbow_k": int(k_scores.attrs["elbow_k"]),
              "k_scores": k_scores,
              "profile": profile, "split_counts": split_counts, "test_metrics": test_metrics,
              "champion_name": champion_name, "champion_cv_auc": champion_cv,
              "champion_train_cv_auc": champion_train_cv, "threshold_table": threshold_table,
              "risk_threshold": risk_threshold, "final_test_metrics": final_test_metrics,
              "fairness": fairness, "l1_l2": l1_l2, "rf_importance": rf_importance.head(10),
               "permutation_importance": perm_series, "rf_oob_score": float(rf_oob.oob_score_),
              "y_test": y_test,
               "rf_search": rf_search, "xgb_search": xgb_search,
               "cv_summary": pd.DataFrame([
                  {"model": "Logistic Regression", "mean_roc_auc": float(logistic_cv["test_score"].mean()),
                   "std_roc_auc": float(logistic_cv["test_score"].std(ddof=1)),
                   "mean_train_roc_auc": float(logistic_cv["train_score"].mean())},
                   {"model": "Random Forest tuned", "mean_roc_auc": float(rf_search.best_score_),
                   "std_roc_auc": float(rf_search.cv_results_["std_test_score"][rf_search.best_index_]),
                   "mean_train_roc_auc": float(rf_search.cv_results_["mean_train_score"][rf_search.best_index_])},
                   {"model": "XGBoost tuned", "mean_roc_auc": float(xgb_search.best_score_),
                   "std_roc_auc": float(xgb_search.cv_results_["std_test_score"][xgb_search.best_index_]),
                   "mean_train_roc_auc": float(xgb_search.cv_results_["mean_train_score"][xgb_search.best_index_])},
               ])}
    _write_report(result)
    _write_registry(result)
    predict_source = ROOT / "src" / "predict.py"
    source = predict_source.read_text(encoding="utf-8")
    import re
    source, substitutions = re.subn(r"^RISK_THRESHOLD = [0-9.]+$", f"RISK_THRESHOLD = {risk_threshold!r}",
                                    source, count=1, flags=re.MULTILINE)
    if substitutions != 1:
        raise RuntimeError("Could not update RISK_THRESHOLD in src/predict.py")
    predict_source.write_text(source, encoding="utf-8")
    return result


def _write_report(result: dict[str, object]) -> None:
    """Write the Part B report from actual in-memory experiment outputs."""
    lines = ["# Modelling report — Part B", "", "## Customer segmentation", "",
             f"Selected K: **{result['best_k']}**. The inertia curvature elbow is K={result['elbow_k']}; silhouette selected the best-separated K in its immediate neighborhood.", "",
             result["k_scores"].to_markdown(index=False, floatfmt=".4f"), "", "### Segment profiles", "",
             result["profile"].to_markdown(index=False, floatfmt=".3f"), "", "## Stratified split", "",
             result["split_counts"].to_markdown(), "", "The always-no-refund baseline accuracy is the majority-class proportion. Accuracy is misleading because it can look high while missing every refund request.", "",
              "## Test-set model metrics (default threshold 0.5)", "", "| Model | Accuracy | Precision | Recall | F1 | ROC AUC | Confusion matrix [[TN,FP],[FN,TP]] |", "|---|---:|---:|---:|---:|---:|---|"]
    majority = max(result["split_counts"]["test"]) / result["split_counts"]["test"].sum()
    baseline_auc = roc_auc_score(result["y_test"], np.zeros(len(result["y_test"])))
    baseline_cm = confusion_matrix(result["y_test"], np.zeros(len(result["y_test"]), dtype=int), labels=[0, 1]).tolist()
    lines.append(f"| Always no refund baseline | {majority:.4f} | 0.0000 | 0.0000 | 0.0000 | {baseline_auc:.4f} | `{baseline_cm}` |")
    for name, metrics in result["test_metrics"].items():
        lines.append(f"| {name} | {metrics['accuracy']:.4f} | {metrics['precision']:.4f} | {metrics['recall']:.4f} | {metrics['f1']:.4f} | {metrics['roc_auc']:.4f} | `{metrics['confusion_matrix']}` |")
    lines += ["", "## Cross-validation and overfitting", "", result["cv_summary"].to_markdown(index=False, floatfmt=".4f"), "",
              f"Champion by training-only 5-fold ROC AUC: **{result['champion_name']}**, mean {result['champion_cv_auc']:.4f}; mean training-fold ROC AUC {result['champion_train_cv_auc']:.4f}.",
              "The difference between training-fold and validation-fold scores is the observed overfit gap; the test set was not used for model selection.",
              "", "## Hyperparameter searches", "",
              f"Random Forest GridSearchCV: {len(result['rf_search'].cv_results_['params'])} combinations; best parameters `{result['rf_search'].best_params_}`; best 5-fold ROC AUC {result['rf_search'].best_score_:.4f}.",
              f"XGBoost RandomizedSearchCV: n_iter=5 over {len(result['xgb_search'].cv_results_['params'])} sampled combinations; best parameters `{result['xgb_search'].best_params_}`; best 5-fold ROC AUC {result['xgb_search'].best_score_:.4f}.",
              "", "### Random Forest search scores", "",
              pd.DataFrame({"parameters": [str(p) for p in result["rf_search"].cv_results_["params"]],
                            "mean_roc_auc": result["rf_search"].cv_results_["mean_test_score"],
                            "std_roc_auc": result["rf_search"].cv_results_["std_test_score"]}).to_markdown(index=False, floatfmt=".4f"),
              "", "### XGBoost sampled search scores", "",
              pd.DataFrame({"parameters": [str(p) for p in result["xgb_search"].cv_results_["params"]],
                            "mean_roc_auc": result["xgb_search"].cv_results_["mean_test_score"],
                            "std_roc_auc": result["xgb_search"].cv_results_["std_test_score"]}).to_markdown(index=False, floatfmt=".4f"),
              "ROC AUC was selected because it evaluates ranking across thresholds and is less tied to the majority class than accuracy.",
              "", "## Cost-based threshold", "", "False positives cost INR 15; false negatives cost INR 120.",
              result["threshold_table"].to_markdown(index=False, floatfmt=".4f"),
              f"Selected `RISK_THRESHOLD = {result['risk_threshold']:.1f}`. The required table uses the held-out test labels, so this threshold has test-set information leakage and its reported cost is optimistic for future data. A production threshold should be selected using a validation set or nested cross-validation.",
              "", "## Regularization and interpretation", "",
              f"L1 logistic regression set {result['l1_l2']['l1_zero_coefficients']} coefficients to zero and removed: {', '.join(result['l1_l2']['l1_removed_features']) or 'none'}. L2 zero coefficients: {result['l1_l2']['l2_zero_coefficients']}.",
              f"Random Forest OOB score: {result['rf_oob_score']:.4f}.", "", "### Random Forest feature importance", "",
              result["rf_importance"].rename("impurity importance").to_frame().to_markdown(floatfmt=".5f"), "",
              "### Permutation importance (ROC AUC decrease; same ten features)", "",
              result["permutation_importance"].rename("mean AUC decrease").to_frame().to_markdown(floatfmt=".5f"),
              "", "High ranking for delay and rating features is consistent with the synthetic label construction. Small or negative permutation effects suggest weak or noisy signal; importance is not causal evidence.",
              "", "## Fairness slice at selected threshold", "",
              pd.DataFrame(result["fairness"]).T.to_markdown(floatfmt=".4f"),
              "", f"The largest observed gap is {max(result['fairness']['absolute_gaps'].values()):.4f}; this is a modest descriptive difference in these synthetic test slices, but it cannot establish real-world acceptability. Before use, validate on representative data; if a gap is material, review label quality, group-specific decision costs, and human-review capacity."]
    (DOCS / "modelling_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_registry(result: dict[str, object]) -> None:
    """Write the required artifact, data, hyperparameter, metric and date registry."""
    from datetime import date

    champion_params = (result["rf_search"].best_params_ if result["champion_name"] == "Random Forest tuned"
                       else result["xgb_search"].best_params_ if result["champion_name"] == "XGBoost tuned"
                       else {"class_weight": "balanced", "max_iter": 2000})
    logistic_metrics = result["test_metrics"]["Logistic Regression"]
    champion_metrics = result["test_metrics"][result["champion_name"].replace(" (L2)", "")]
    text = ("# Model registry\n\n"
            "| Version | File | Training data | Model type | Key hyperparameters | Test ROC AUC | Test F1 | Date |\n"
            "|---|---|---|---|---|---:|---:|---|\n"
            f"| v1 | `model_v1.pkl` | `data/processed/orders_model.csv` | Logistic Regression baseline | `class_weight=balanced`, `max_iter=2000`, `C=1.0` | {logistic_metrics['roc_auc']:.4f} | {logistic_metrics['f1']:.4f} | {date.today().isoformat()} |\n"
            f"| v2 | `model_v2.pkl` | `data/processed/orders_model.csv` | {result['champion_name']} | `{champion_params}` | {champion_metrics['roc_auc']:.4f} | {champion_metrics['f1']:.4f} | {date.today().isoformat()} |\n\n"
            f"Segmenter: `segmenter.pkl`, K={result['best_k']}. `RISK_THRESHOLD={result['risk_threshold']:.1f}` is the least-cost point in the required test-cost table; this use of test labels is disclosed in the report.")
    (MODELS / "model_registry.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    output = train_models()
    print(f"Champion: {output['champion_name']} | CV ROC AUC={output['champion_cv_auc']:.4f} | threshold={output['risk_threshold']:.1f}")
