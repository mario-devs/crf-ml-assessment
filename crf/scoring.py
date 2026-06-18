# Score the HA-CRF questionnaire.
# Formula (all scores 0-10):
#   subscale  = mean(items in subscale) / 3 * 10
#   overall   = mean(all 15 items)      / 3 * 10 * Q17_multiplier

import ast
import pandas as pd
from . import config


def build_answer_scores(questions):
    # Map answer text -> 0-3 for each symptom item (flipped for reverse-scored items).
    answer_scores = {}
    for _, row in questions.iterrows():
        qid = int(row["id"])
        if qid not in config.SYMPTOM_IDS:
            continue
        options = ast.literal_eval(str(row["question_available_answers"]))
        last    = len(options) - 1
        reverse = qid in config.REVERSE_SCORED_IDS
        answer_scores[qid] = {
            text.strip().lower(): float(last - pos if reverse else pos)
            for pos, text in enumerate(options)
        }
    return answer_scores


def _scored_items(responses, questions):
    # Recode the 15 symptom answer columns from text to 0-3 numbers.
    answer_scores = build_answer_scores(questions)
    scored = pd.DataFrame(index=responses.index)
    for qid, mapping in answer_scores.items():
        scored[qid] = (responses[f"question_{qid}"]
                       .astype(str).str.strip().str.lower()
                       .map(mapping))
    return scored


def score_responses(responses, questions):
    # Return identifier columns + physical, mental, emotional, overall scores.
    # Any incomplete response produces NaN instead of a biased score.
    scored = _scored_items(responses, questions)

    def subscale(ids):
        return scored[ids].sum(axis=1, min_count=len(ids)) / len(ids) / 3 * 10

    q17 = (responses[f"question_{config.Q17_ID}"]
           .astype(str).str.strip().str.lower()
           .map(config.Q17_MULTIPLIER))

    out = responses[["patient_id", "nummer", "group", "week", "intended_date"]].copy()
    out["physical"]  = subscale(config.PHYSICAL_IDS)
    out["mental"]    = subscale(config.MENTAL_IDS)
    out["emotional"] = subscale(config.EMOTIONAL_IDS)
    out["overall"]   = scored[config.SYMPTOM_IDS].sum(axis=1, min_count=15) / 15 / 3 * 10 * q17
    return out
