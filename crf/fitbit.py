# Load raw Fitbit data streams into clean DataFrames.

import json
import pandas as pd
from pathlib import Path
from . import config


def _jsons(folder, nummer):
    # All JSON files for a given Nummer in a folder.
    return sorted(Path(folder).glob(f"{nummer}_*.json"))


def load_active_zones(nummer):
    # Daily minutes: sedentary / lightly / fairly / very active.
    rows = []
    for f in _jsons(config.AZ_DIR, nummer):
        rows.extend(json.load(open(f)))
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    return df.drop_duplicates("date").set_index("date").sort_index()


def load_sleep(nummer):
    # One row per sleep session. is_main=False means it is a nap.
    sessions = []
    for f in _jsons(config.SLEEP_DIR, nummer):
        sessions.extend(json.load(open(f))["sleep"])
    if not sessions:
        return pd.DataFrame()
    df = pd.DataFrame([{
        "date":         pd.to_datetime(s["dateOfSleep"]),
        "start":        pd.to_datetime(s["startTime"]),
        "end":          pd.to_datetime(s["endTime"]),
        "duration_min": s["duration"] / 60000,
        "efficiency":   s.get("efficiency"),
        "is_main":      s.get("isMainSleep", True),
    } for s in sessions])
    return df.sort_values("start").reset_index(drop=True)


def load_heart_rate(nummer):
    # Minute-level heart rate readings.
    frames = [pd.read_csv(f) for f in sorted(Path(config.HR_DIR).glob(f"{nummer}_*.csv"))]
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df["datetime"] = pd.to_datetime(df["date"] + " " + df["time"])
    df["date"]     = pd.to_datetime(df["date"])
    return (df[["date", "datetime", "value"]]
            .drop_duplicates("datetime")
            .sort_values("datetime")
            .reset_index(drop=True))


def load_hrv(nummer):
    # 5-minute RMSSD readings recorded during sleep.
    rows = []
    for f in _jsons(config.HRV_DIR, nummer):
        for day in json.load(open(f)):
            for m in day["minutes"]:
                rows.append({"datetime": pd.to_datetime(m["minute"]),
                             "rmssd":    m["value"]["rmssd"]})
    if not rows:
        return pd.DataFrame()
    return (pd.DataFrame(rows)
            .drop_duplicates("datetime")
            .sort_values("datetime")
            .reset_index(drop=True))


def _client_id(nummer):
    # The calories NEW files use a Fitbit ClientID instead of Nummer.
    # Look it up from the study roster.
    roster = pd.read_excel(config.ROSTER_FILE)[["ClientID", "Nummer"]]
    row = roster[roster["Nummer"] == nummer]
    return row.iloc[0]["ClientID"] if not row.empty else None


def load_calories(nummer):
    # Daily total calorie burn from the calories NEW export.
    cid = _client_id(nummer)
    if not cid:
        return pd.Series(dtype=float)
    daily = {}
    for f in sorted(Path(config.CAL_DIR).glob(f"{cid}_*.json")):
        for date, records in json.load(open(f)).items():
            daily[date] = sum(r["value"] for r in records)
    s = pd.Series(daily, name="calories")
    s.index = pd.to_datetime(s.index)
    return s.sort_index()
