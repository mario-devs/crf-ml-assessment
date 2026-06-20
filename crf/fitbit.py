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
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    # Older files may lack minutesVeryActive — fill with 0.
    for col in ["minutesLightlyActive", "minutesFairlyActive", "minutesVeryActive"]:
        if col not in df.columns:
            df[col] = 0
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
    # RMSSD readings during sleep. Two file formats exist:
    # - minute-level: {dateTime, minutes: [{minute, value: {rmssd, ...}}]}
    # - daily summary: {dateTime, value: {dailyRmssd, deepRmssd}}
    rows = []
    for f in _jsons(config.HRV_DIR, nummer):
        for day in json.load(open(f)):
            # session_date is the date Fitbit assigns to this sleep session.
            # Readings physically fall in early morning, so their timestamp
            # may be on the next calendar day — filter by session_date, not datetime.
            session_date = pd.to_datetime(day["dateTime"]).date()
            if "minutes" in day:
                for m in day["minutes"]:
                    rows.append({"session_date": session_date,
                                 "datetime":     pd.to_datetime(m["minute"]),
                                 "rmssd":        m["value"]["rmssd"]})
            elif "value" in day:
                rows.append({"session_date": session_date,
                             "datetime":     pd.to_datetime(day["dateTime"]),
                             "rmssd":        day["value"]["dailyRmssd"]})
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


# ---- feature extraction ----

def extract_features(nummer, intended_date):
    # Compute summary features for the 7-day window ending on intended_date.
    # Returns a dict of features, or None if fewer than 4 days have Fitbit data.
    end   = pd.Timestamp(intended_date)
    start = end - pd.Timedelta(days=6)

    feat = {}

    # Active zones: exclude days where sedentary=1440 (watch not worn).
    az = load_active_zones(nummer)
    if az.empty:
        return None
    week_az = az.loc[start:end]
    valid   = week_az[week_az["minutesSedentary"] < 1440]
    feat["days_with_data"] = len(valid)
    if len(valid) < 4:
        return None
    feat["active_min"] = (
        valid["minutesLightlyActive"] +
        valid["minutesFairlyActive"]  +
        valid["minutesVeryActive"]
    ).mean()

    # Sleep: extract sleep features and use to correct sedentary minutes.
    sl = load_sleep(nummer)
    if not sl.empty:
        week_sl = sl[(sl["date"] >= start) & (sl["date"] <= end)]
        main    = week_sl[week_sl["is_main"]]
        naps    = week_sl[~week_sl["is_main"]]

        feat["sleep_hours"]      = main["duration_min"].mean() / 60
        feat["sleep_efficiency"] = main["efficiency"].mean()
        feat["nap_count"]        = len(naps)
        feat["nap_minutes"]      = naps["duration_min"].sum()

        # Waking sedentary = raw sedentary minus all sleep/nap time that day.
        sleep_per_day = week_sl.groupby(week_sl["date"].dt.date)["duration_min"].sum()
        waking = valid["minutesSedentary"] - valid.index.map(
            lambda d: sleep_per_day.get(d.date(), 0))
        feat["waking_sedentary_min"] = waking.clip(lower=0).mean()

    # HRV: mean RMSSD over the week (measured during sleep by the device).
    hrv = load_hrv(nummer)
    if not hrv.empty:
        week_hrv = hrv[(hrv["session_date"] >= start.date()) & (hrv["session_date"] <= end.date())]
        feat["hrv_rmssd"] = week_hrv["rmssd"].mean()

    # Heart rate: mean HR and resting HR (mean during 00:00-08:00 as proxy).
    hr = load_heart_rate(nummer)
    if not hr.empty:
        week_hr = hr[(hr["date"] >= start) & (hr["date"] <= end)]
        feat["mean_hr"]    = week_hr["value"].mean()
        night_hr           = week_hr[week_hr["datetime"].dt.hour < 8]
        feat["resting_hr"] = night_hr["value"].mean() if len(night_hr) > 0 else None

    # Calories: mean daily calorie burn over valid days.
    cal = load_calories(nummer)
    if not cal.empty:
        week_cal = cal[(cal.index >= start) & (cal.index <= end)]
        feat["daily_calories"] = week_cal.sum() / feat["days_with_data"]

    return feat


def build_feature_table(scores):
    # Add Fitbit feature columns to the scored questionnaire table.
    # One row per patient-week; weeks with insufficient Fitbit data get NaN.
    rows = []
    for _, row in scores.iterrows():
        if pd.isna(row["nummer"]):
            continue
        feat = extract_features(int(row["nummer"]), row["intended_date"])
        rows.append({"patient_id": row["patient_id"],
                     "week":       row["week"],
                     **(feat or {})})
    return scores.merge(pd.DataFrame(rows), on=["patient_id", "week"], how="left")
