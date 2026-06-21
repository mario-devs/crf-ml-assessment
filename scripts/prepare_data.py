"""Run the full data preparation pipeline and print a summary.

Usage:
    python -m scripts.prepare_data
"""
from crf.questionnaire import load_responses, load_questions
from crf.scoring import score_responses
from crf.fitbit import build_feature_table


def main():
    questions = load_questions()
    responses = load_responses()
    scores    = score_responses(responses, questions)
    dataset   = build_feature_table(scores)

    patients = dataset[dataset["group"] == "survivor"]

    print("=== Cohort ===")
    print(f"Patients (survivors) : {patients['nummer'].nunique()} people / {len(patients)} responses")
    print(f"Controls (healthy)   : {dataset[dataset['group'] == 'control']['nummer'].nunique()} people")
    print(f"Weeks covered        : {sorted(int(w) for w in dataset['week'].unique())}")

    print("\n=== Patient completion per week ===")
    print(patients.groupby("week")["nummer"].nunique().to_string())

    print("\n=== HA-CRF scores, patients only (0-10) ===")
    print(patients[["physical", "mental", "emotional", "overall"]]
          .describe().round(2).to_string())

    fitbit_cols = ["active_min", "waking_sedentary_min", "sleep_hours",
                   "sleep_efficiency", "nap_count", "nap_minutes", "hrv_rmssd",
                   "resting_hr", "mean_hr", "daily_calories"]

    print("\n=== Fitbit features, patients only ===")
    print(patients[fitbit_cols].describe().round(2).to_string())

    weeks_with_fitbit = patients[fitbit_cols[0]].notna().sum()
    print(f"\nPatient-weeks with Fitbit data: {weeks_with_fitbit} / {len(patients)}")


if __name__ == "__main__":
    main()
