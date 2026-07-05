# Predict high vs. low fatigue weeks from Fitbit features using Random Forest.
# Binary target: overall HA-CRF score > 5.0 = high fatigue.
# Evaluated with leave-one-patient-out cross-validation (one fold per patient).
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler

from crf.questionnaire import load_responses, load_questions
from crf.scoring import score_responses
from crf.fitbit import build_feature_table


FITBIT_COLS = [
    "active_min", "waking_sedentary_min", "sleep_hours",
    "sleep_efficiency", "nap_count", "nap_minutes",
    "hrv_rmssd", "resting_hr", "mean_hr", "daily_calories",
]

HIGH_FATIGUE_THRESHOLD = 5.0


def load_dataset():
    questions = load_questions()
    responses = load_responses()
    scores    = score_responses(responses, questions)
    return build_feature_table(scores)


def prepare_features(dataset):
    # Survivors only; drop any row missing a Fitbit feature or the overall score.
    survivors = dataset[dataset["group"] == "survivor"].copy()
    survivors = survivors.dropna(subset=FITBIT_COLS + ["overall"])
    survivors["high_fatigue"] = (survivors["overall"] > HIGH_FATIGUE_THRESHOLD).astype(int)
    return survivors


def run_lopo_cv(survivors):
    # Scaler is fit on the training fold each time to avoid data leakage.
    X      = survivors[FITBIT_COLS].values
    y      = survivors["high_fatigue"].values
    groups = survivors["nummer"].values

    logo = LeaveOneGroupOut()
    y_true, y_pred, y_prob = [], [], []
    importances = np.zeros(len(FITBIT_COLS))
    n_folds = 0

    for train_idx, test_idx in logo.split(X, y, groups):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train         = y[train_idx]

        scaler  = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test  = scaler.transform(X_test)

        clf = RandomForestClassifier(n_estimators=100, random_state=42)
        clf.fit(X_train, y_train)

        y_true.extend(y[test_idx])
        y_pred.extend(clf.predict(X_test))
        y_prob.extend(clf.predict_proba(X_test)[:, 1])
        importances += clf.feature_importances_
        n_folds += 1

    return (
        np.array(y_true),
        np.array(y_pred),
        np.array(y_prob),
        importances / n_folds,
    )


def print_results(y_true, y_pred, y_prob):
    acc = accuracy_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_prob)
    print(f"\nLeave-one-patient-out CV  ({len(y_true)} patient-weeks)")
    print(f"Accuracy: {acc:.2f}    AUC: {auc:.2f}\n")
    print(classification_report(
        y_true, y_pred,
        target_names=["Low fatigue", "High fatigue"],
        digits=2,
    ))


def plot_importances(importances, path):
    order  = np.argsort(importances)
    labels = [FITBIT_COLS[i].replace("_", " ") for i in order]
    values = importances[order]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(labels, values, color="steelblue")
    ax.set_xlabel("Mean decrease in impurity (averaged over LOPO folds)")
    ax.set_title("Random Forest — feature importances")
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {path}")


def main():
    dataset   = load_dataset()
    survivors = prepare_features(dataset)

    n_high = survivors["high_fatigue"].sum()
    n_low  = len(survivors) - n_high
    print(f"Patient-weeks with complete data: {len(survivors)}")
    print(f"  High fatigue (score > {HIGH_FATIGUE_THRESHOLD}): {n_high}")
    print(f"  Low  fatigue                                   : {n_low}")

    y_true, y_pred, y_prob, importances = run_lopo_cv(survivors)
    print_results(y_true, y_pred, y_prob)
    plot_importances(importances, "docs/rf_evaluation.png")


if __name__ == "__main__":
    main()
