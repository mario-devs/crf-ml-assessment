# Paths and study constants used across the project.

from pathlib import Path

DATA_DIR           = Path("./data")
QUESTIONNAIRE_DIR  = DATA_DIR / "vragenlijst"

# One Excel file per study week, weeks 1-9.
QUESTIONNAIRE_FILE = "week{week}_vermoeidheid_week_06-06-2025.xlsx"
N_WEEKS            = 9

# Fitbit data folders (one folder per stream, files named by Nummer).
AZ_DIR    = DATA_DIR / "activezone minutes"
SLEEP_DIR = DATA_DIR / "sleep"
HR_DIR    = DATA_DIR / "heart rate"
HRV_DIR   = DATA_DIR / "hrv"
CAL_DIR   = DATA_DIR / "calories NEW"  # files use ClientID not Nummer

# Roster maps ClientID (Fitbit export code) -> Nummer (used for calories NEW).
ROSTER_FILE = DATA_DIR / "datadownload.xlsx"

# Participant info. The study has two groups: breast-cancer survivors (the
# patients) and healthy controls. The "borstkanker" column marks which.
PIF_FILE   = DATA_DIR / "Vragenlijst gegevens uit PIF.xlsx"
PIF_SHEET  = "Vragenlijst B"
GROUP_COL  = "borstkanker"          # ja = survivor (patient), nee = control
GROUP_MAP  = {"ja": "survivor", "nee": "control"}

# The 15 symptom item IDs, split into three subscales.
PHYSICAL_IDS  = [9668376083, 6258701732, 6370141573, 9476467466, 6884851944]  # "in je lijf"
MENTAL_IDS    = [1266291554, 6862084566, 3776667623, 1841110800, 5185390288]  # "in je hoofd"
EMOTIONAL_IDS = [5879067772, 6804717662, 3510363114, 7361248698, 6004542048]  # "emoties"
SYMPTOM_IDS   = PHYSICAL_IDS + MENTAL_IDS + EMOTIONAL_IDS

# These two items are positively phrased, so their 0-3 scale is flipped.
REVERSE_SCORED_IDS = {6370141573, 6004542048}

# Q17: number of fatigue days last week. Scales the overall score.
Q17_ID = 3457746608
Q17_MULTIPLIER = {
    "geen dag":  0.85,
    "1-2 dagen": 0.90,
    "3-5 dagen": 0.95,
    "6-7 dagen": 1.00,
}

# Q16 is collected but not part of the HA-CRF score.
Q16_ID = 4488672595
