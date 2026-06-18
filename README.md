CRF Fatigue

Predicting weekly cancer-related fatigue in breast cancer survivors using Fitbit data.
The study follows 42 patients and 41 healthy controls over 9 weeks.
Fatigue is measured with the HA-CRF questionnaire, scored into physical, mental, emotional and overall (0-10).

This repo has the code for loading the questionnaire data, scoring it, and later extracting Fitbit features and training a prediction model.

How to run

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -e .
    python -m scripts.prepare_data

Files

    crf/config.py            paths and scoring constants
    crf/questionnaire.py     reads the weekly excel files and labels the groups
    crf/scoring.py           computes the HA-CRF fatigue scores
    scripts/prepare_data.py  runs everything and prints a summary
