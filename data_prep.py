"""Data preparation for the 2021 Remote Working Survey classifier.

Loads the raw 2021 file, gives the questions short names, parses the survey's text answers into numbers,
builds the 3-class target and defines the leakage-safe feature sets used by src/train.py, app/main.py and the notebook.

Columns are located by POSITION in the raw file (several questions share the same long prefix, so names are fragile)
and every position is checked against a fragment of the question text, so a re-ordered file fails loudly.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_2021 = ROOT / "data" / "raw" / "2021_rws.csv"
RAW_2020 = ROOT / "data" / "raw" / "2020_rws.csv"
SURVEY_YEAR = 2021

# ---------------------------------------------------------------- raw columns: short name -> (position, text fragment)
COLUMNS = {
    "response_id": (0, "Response ID"),
    "birth_year": (1, "year were you born"),
    "gender": (2, "your gender"),
    "tenure": (3, "How long have you been in your current job"),
    "industry": (4, "describes your industry"),
    "occupation": (5, "describes your current occupation"),
    "org_size": (6, "How many people are currently employed"),
    "household": (7, "describes your household"),
    "metro_regional": (8, "Metro or Regional"),
    "remote_share_q4_2020": (9, "how much of your work time did you spend working remotely in the last quarter"),
    "pref_q4_2020": (10, "would you have preferred to work remotely during the last quarter"),
    "remote_share_2021": (11, "how much of your work time have you spent working remotely this year"),
    "pref_2021": (12, "would you have preferred to work remotely so far this year"),
    "TARGET_RAW": (13, "Going forward, how much of your work time would you prefer to work remotely"),
    "employer_updated_policy": (14, "Has your employer changed or updated their policy"),
    "worked_hybrid_day": (15, "worked part of your day remotely"),
    "hybrid_frequency_now": (16, "How often do you work this way"),
    "hybrid_frequency_preferred": (17, "How often would you like to work this way"),
    "attendance_policy": (18, "must be at the employer"),
    "required_attendance_share": (19, "policy require you to be at their workplace"),
    "policy_suits_me": (20, "remote working policy suits me"),
    "policy_choose_how_much": (21, "I get to choose how much work I do remotely"),
    "policy_choose_days": (22, "I choose which days I work remotely"),
    "manager_discretion": (23, "My direct manager has discretion"),
    "policy_feeling": (24, "How do you feel about your employer"),
    "org_encouraged": (25, "My organisation encouraged people to work remotely"),
    "org_prepared": (26, "My organisation was well prepared"),
    "common_in_org": (27, "It was common for people in my organisation"),
    "easy_permission": (28, "It was easy to get permission"),
    "easy_collaboration": (29, "I could easily collaborate"),
    "promotion_risk": (30, "reduces my chances of promotion"),
    "more_breaks": (31, "I take more regular breaks"),
    "positive_for_employer": (32, "positive or a negative for your employer"),
    "supportive_party": (33, "Who is most supportive"),
    "future_employer_encourage": (34, "My employer would encourage more remote working"),
    "future_employer_support": (35, "My employer would make changes to support remote working"),
    "future_more_choice": (36, "I would have more choice"),
    "pay_cut_interest": (47, "Would you be interested in negotiating"),
    "manages_people": (96, "Do you manage people"),
    "productivity_raw": (107, "how productive are you, each hour, when you work remotely"),
}

# ---------------------------------------------------------------- answer scales
TENURE_ORDER = {"Between 6 and 12 months": 1, "Between 1 and 5 years": 2, "More than 5 years": 3}
ORG_SIZE_ORDER = {"I am a sole trader/owner-operator": 1, "Between 1 and 4": 2, "Between 5 and 19": 3, "Between 20 and 199": 4, "More than 200": 5}
AGREE = {"strongly disagree": 1, "somewhat disagree": 2, "neither agree nor disagree": 3, "somewhat agree": 4, "strongly agree": 5}
POSNEG = {"strongly negative": 1, "somewhat negative": 2, "neither positive nor negative": 3, "somewhat positive": 4, "strongly positive": 5}
LIKELY = {"very unlikely": 1, "somewhat unlikely": 2, "neither unlikely or likely": 3, "somewhat likely": 4, "very likely": 5}
YES_NO = {"yes": 1.0, "no": 0.0}
AGE_BINS, AGE_LABELS = [0, 29, 39, 49, 59, 200], ["18-29", "30-39", "40-49", "50-59", "60+"]

# ---------------------------------------------------------------- target
TARGET_CLASSES = ["none_or_minimal", "some", "majority"]
TARGET_LABELS = {"none_or_minimal": "No or minimal remote working (prefers none, or under 10% of time)",
                 "some": "Some remote working (10% up to and including 50% of time)",
                 "majority": "Mostly remote (60% to 100% of time)"}

# ---------------------------------------------------------------- feature sets (cumulative: A ⊂ B ⊂ C)
PROFILE_NUM = ["tenure_rank", "org_size_rank"]
PROFILE_CAT = ["age_group", "industry", "occupation", "household", "metro_regional"]
PROFILE_BIN = ["manages_people"]
EXPERIENCE_NUM = ["remote_share_q4_2020", "remote_share_2021", "hybrid_frequency_now_pct", "required_attendance_share_pct",
                  "policy_choose_how_much", "policy_choose_days", "manager_discretion",
                  "org_encouraged", "org_prepared", "common_in_org", "easy_permission"]
EXPERIENCE_CAT = ["attendance_policy", "supportive_party"]
EXPERIENCE_BIN = ["employer_updated_policy", "worked_hybrid_day"]
ATTITUDE_NUM = ["policy_suits_me", "policy_feeling", "easy_collaboration", "promotion_risk", "more_breaks", "positive_for_employer",
                "future_employer_encourage", "future_employer_support", "future_more_choice", "productivity_pct"]
ATTITUDE_CAT: list = []
ATTITUDE_BIN = ["pay_cut_interest"]

FEATURE_SETS = {
    "A_profile": {"num": PROFILE_NUM, "bin": PROFILE_BIN, "cat": PROFILE_CAT},
    "B_profile_experience": {"num": PROFILE_NUM + EXPERIENCE_NUM, "bin": PROFILE_BIN + EXPERIENCE_BIN, "cat": PROFILE_CAT + EXPERIENCE_CAT},
    "C_plus_attitudes": {"num": PROFILE_NUM + EXPERIENCE_NUM + ATTITUDE_NUM, "bin": PROFILE_BIN + EXPERIENCE_BIN + ATTITUDE_BIN,
                         "cat": PROFILE_CAT + EXPERIENCE_CAT + ATTITUDE_CAT},
}

EXCLUDED = {
    "response_id": "row label only, not an employee identifier",
    "gender": "sensitive attribute; kept only for the fairness check, never a model input",
    "birth_year": "replaced by age_group (less identifying)",
    "pref_q4_2020": "the same preference construct as the target (different reference period): target leakage",
    "pref_2021": "the same preference construct as the target (different reference period): target leakage",
    "hybrid_frequency_preferred": "a stated preference about hybrid work: target leakage",
    "TARGET_RAW": "the target itself",
}


def feature_lists(fs_name: str):
    """(numeric + binary columns, categorical columns) for a feature set."""
    fs = FEATURE_SETS[fs_name]
    return fs["num"] + fs["bin"], list(fs["cat"])


# ---------------------------------------------------------------- parsers
def parse_percent(s: pd.Series) -> pd.Series:
    """Survey share-of-time answers -> number 0-100. 'Less than 10%' -> 5 (midpoint); 'prefer not' / 'Rarely or never' -> 0; blank stays NaN."""
    def one(v):
        if pd.isna(v):
            return np.nan
        t = str(v).strip().lower()
        if t.startswith("i would prefer not") or t.startswith("rarely or never"):
            return 0.0
        if t.startswith("less than 10%"):
            return 5.0
        num = t.split("%")[0].strip()
        try:
            return float(num)
        except ValueError as e:
            raise ValueError(f"unrecognised percentage answer: {v!r}") from e
    return s.map(one).astype(float)


def parse_productivity(s: pd.Series) -> pd.Series:
    """Self-reported productivity answer -> signed percent (+ more productive remotely, - less, 0 same)."""
    def one(v):
        if pd.isna(v):
            return np.nan
        t = str(v).replace("’", "'").lower()
        if "about same" in t or "about the same" in t:
            return 0.0
        pct = float(t.split("%")[0].split()[-1])
        return pct if "more productive" in t else -pct
    return s.map(one).astype(float)


def map_scale(s: pd.Series, scale: dict, name: str) -> pd.Series:
    out = s.astype(str).str.strip().str.lower().map(scale)
    bad = s[out.isna() & s.notna()].unique()
    if len(bad):
        raise ValueError(f"{name}: unexpected answers {list(bad)[:5]}")
    return out.astype(float)


def make_target(s: pd.Series) -> pd.Series:
    """Preferred post-COVID remote share -> 3 ordered classes. Under 10% -> none_or_minimal; 10-50% -> some; 60-100% -> majority."""
    pct = parse_percent(s)
    return pd.cut(pct, bins=[-1, 9.99, 50.01, 100.01], labels=TARGET_CLASSES).astype(str)


# ---------------------------------------------------------------- loading and model table
def load_2021(path: Path = RAW_2021) -> pd.DataFrame:
    """Raw 2021 file with short column names (only the columns listed in COLUMNS)."""
    raw = pd.read_csv(path, encoding="utf-8-sig")
    if raw.shape != (1512, 109):
        raise ValueError(f"expected the 2021 file to be 1,512 x 109, got {raw.shape}")
    out = {}
    for name, (pos, fragment) in COLUMNS.items():
        col = raw.columns[pos]
        if fragment.lower() not in " ".join(col.split()).lower():
            raise ValueError(f"column {pos} does not look like {name!r}: {col[:90]!r}")
        out[name] = raw[col].map(lambda v: v.strip() if isinstance(v, str) else v)
    return pd.DataFrame(out)


def build_model_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per respondent: every candidate feature, gender (fairness checks only) and the target. No missing values."""
    t = pd.DataFrame(index=df.index)
    age = SURVEY_YEAR - df["birth_year"].astype(int)
    t["age_group"] = pd.cut(age, bins=AGE_BINS, labels=AGE_LABELS).astype(str)
    t["tenure_rank"] = df["tenure"].map(TENURE_ORDER).astype(float)
    t["org_size_rank"] = df["org_size"].map(ORG_SIZE_ORDER).astype(float)
    for c in ["industry", "occupation", "household", "metro_regional", "attendance_policy", "supportive_party"]:
        t[c] = df[c].astype(str)
    for c in ["manages_people", "employer_updated_policy", "worked_hybrid_day", "pay_cut_interest"]:
        t[c] = map_scale(df[c], YES_NO, c)
    t["remote_share_q4_2020"] = parse_percent(df["remote_share_q4_2020"])
    t["remote_share_2021"] = parse_percent(df["remote_share_2021"])
    # asked only of people who have worked hybrid days / whose employer requires attendance: structural zeros, not unknowns
    t["hybrid_frequency_now_pct"] = parse_percent(df["hybrid_frequency_now"]).fillna(0.0)
    t["required_attendance_share_pct"] = parse_percent(df["required_attendance_share"]).fillna(0.0)
    for c in ["policy_suits_me", "policy_choose_how_much", "policy_choose_days", "manager_discretion", "org_encouraged", "org_prepared",
              "common_in_org", "easy_permission", "easy_collaboration", "promotion_risk", "more_breaks"]:
        t[c] = map_scale(df[c], AGREE, c)
    for c in ["policy_feeling", "positive_for_employer"]:
        t[c] = map_scale(df[c], POSNEG, c)
    for c in ["future_employer_encourage", "future_employer_support", "future_more_choice"]:
        t[c] = map_scale(df[c], LIKELY, c)
    t["productivity_pct"] = parse_productivity(df["productivity_raw"])
    t["gender"] = df["gender"].astype(str)
    t["target"] = make_target(df["TARGET_RAW"])
    if t.isna().any().any():
        raise ValueError(f"missing values after preparation in: {t.columns[t.isna().any()].tolist()}")
    return t
