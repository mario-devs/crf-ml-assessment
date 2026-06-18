"""Run Phase 1 (data preparation) and print a cohort / outcome summary.

Usage:
    python -m scripts.prepare_data
"""
from crf.questionnaire import load_responses, load_questions
from crf.scoring import score_responses


def main():
    questions = load_questions()
    responses = load_responses()
    scores = score_responses(responses, questions)

    # Patients = breast-cancer survivors; controls are the healthy comparison group.
    patients = scores[scores["group"] == "survivor"]
    controls = scores[scores["group"] == "control"]

    print("=== Cohort (case-control) ===")
    print(f"Patients (survivors) : {patients['nummer'].nunique()} people / {len(patients)} responses")
    print(f"Controls (healthy)   : {controls['nummer'].nunique()} people / {len(controls)} responses")
    print(f"Weeks covered        : {sorted(int(w) for w in scores['week'].unique())}")

    print("\n=== Patient completion per week ===")
    print(patients.groupby("week")["nummer"].nunique().to_string())

    print("\n=== HA-CRF scores, patients only (0-10) ===")
    print(patients[["physical", "mental", "emotional", "overall"]]
          .describe().round(2).to_string())


if __name__ == "__main__":
    main()
