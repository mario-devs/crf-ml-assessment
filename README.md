# CRF Fatigue

Analysis of weekly cancer-related fatigue trajectories in breast cancer survivors using Fitbit wearable data and the HA-CRF questionnaire.
The study follows 42 breast cancer survivors and 41 healthy controls over 9 consecutive weeks.
Fatigue is measured weekly with the HA-CRF questionnaire, scored into physical, mental, emotional and overall dimensions (0-10 scale).

## Data privacy

All participant data (questionnaire exports, Fitbit files, participant information) lives outside this repository and is never committed.
The data/ folder is excluded by .gitignore. Only the analysis code and anonymised output figures are tracked.

## How to run

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -e .

Place the study data in a data/ folder at the repository root (see crf/config.py for the expected layout), then run from the root:

    python scripts/prepare_data.py
    python scripts/cluster_trajectories.py
    python scripts/predict_fatigue.py

## Files

    crf/config.py                 paths and scoring constants
    crf/questionnaire.py          reads the weekly excel files and labels the groups
    crf/scoring.py                computes the HA-CRF fatigue scores
    crf/fitbit.py                 loads and aggregates Fitbit sensor data into weekly features
    scripts/prepare_data.py       loads and scores the questionnaire data, prints a summary
    scripts/cluster_trajectories.py   clusters patients by 9-week fatigue trajectory (k-means, k=3),
                                      compares Fitbit features across clusters with Kruskal-Wallis tests
    scripts/predict_fatigue.py    trains a Random Forest to predict high vs low fatigue weeks,
                                  evaluated with leave-one-patient-out cross-validation

## Outputs (saved to docs/)

    trajectories_k2.png       two-cluster fatigue trajectory plot
    trajectories_k3.png       three-cluster fatigue trajectory plot (main result)
    cluster_validation.png    elbow and silhouette plots justifying k=3
    fitbit_by_cluster.png     mean Fitbit features per cluster with Kruskal-Wallis p-values
    rf_evaluation.png         Random Forest feature importances from LOPO-CV

## Context

Research project for the University of Twente (April to June 2026), by Mario Pérez Ramírez and Wasiim Youssouf Mbechezi.
