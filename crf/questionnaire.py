# Load and clean the 9 weekly HA-CRF Excel files into one table.

import pandas as pd
from . import config


def load_id_map():
    # Link each questionnaire UUID to its Fitbit Nummer (saved in first_name).
    id_map = {}
    for week in range(1, config.N_WEEKS + 1):
        path = config.QUESTIONNAIRE_DIR / config.QUESTIONNAIRE_FILE.format(week=week)
        answers = pd.read_excel(path, sheet_name="answers")
        for patient_id, first_name in answers[["patient_id", "first_name"]].drop_duplicates().itertuples(index=False):
            try:
                id_map.setdefault(patient_id, int(first_name))
            except (ValueError, TypeError):
                continue
    return id_map


def load_groups():
    # Label each Nummer 'survivor' (breast-cancer patient) or 'control' (healthy).
    pif = pd.read_excel(config.PIF_FILE, sheet_name=config.PIF_SHEET)
    group = pif[config.GROUP_COL].astype(str).str.strip().str.lower().map(config.GROUP_MAP)
    return dict(zip(pif["Nummer"], group))


def load_questions():
    # The question list is the same every week, so read week 1 only.
    path = config.QUESTIONNAIRE_DIR / config.QUESTIONNAIRE_FILE.format(week=1)
    return pd.read_excel(path, sheet_name="questions")


def load_responses():
    # Combine all 9 weeks; if a week was answered twice, keep the first.
    frames = []
    for week in range(1, config.N_WEEKS + 1):
        path = config.QUESTIONNAIRE_DIR / config.QUESTIONNAIRE_FILE.format(week=week)
        df = pd.read_excel(path, sheet_name="answers")
        df["week"] = week
        frames.append(df)

    responses = pd.concat(frames, ignore_index=True)
    responses["intended_date"] = pd.to_datetime(responses["intended_date"])

    responses = (responses
                 .sort_values("intended_date")
                 .drop_duplicates(subset=["patient_id", "week"], keep="first")
                 .reset_index(drop=True))

    responses["nummer"] = responses["patient_id"].map(load_id_map())
    responses["group"]  = responses["nummer"].map(load_groups())
    return responses
