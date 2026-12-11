"""Synthetic example respondents (not real survey rows) for testing the API.
Usage: python scripts/make_example_request.py   -> writes docs/example_requests.json"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = {"age": 38, "industry": "Information Media and Telecommunications", "occupation": "Professionals - ICT Professionals", "household": "Couple with dependent children",
        "metro_regional": "Metro", "tenure": "Between 1 and 5 years", "org_size": "More than 200", "manages_people": False, "remote_share_q4_2020": 60,
        "remote_share_2021": 70, "hybrid_frequency_now_pct": 50, "required_attendance_share_pct": 40, "employer_updated_policy": True, "worked_hybrid_day": True,
        "attendance_policy": "Yes", "supportive_party": "They are about the same", "policy_choose_how_much": 3, "policy_choose_days": 4, "manager_discretion": 4,
        "org_encouraged": 4, "org_prepared": 4, "common_in_org": 4, "easy_permission": 4}


def examples() -> dict:
    mostly_remote = dict(BASE)
    office_based = {**BASE, "age": 57, "industry": "Manufacturing", "occupation": "Machinery operators and drivers - Machine and Stationary Plant Operators", "household": "Couple with no dependent children", "metro_regional": "Regional",
                    "tenure": "More than 5 years", "org_size": "Between 20 and 199", "remote_share_q4_2020": 0, "remote_share_2021": 0, "hybrid_frequency_now_pct": 0, "required_attendance_share_pct": 100,
                    "employer_updated_policy": False, "worked_hybrid_day": False, "attendance_policy": "Yes", "supportive_party": "Senior leadership", "policy_choose_how_much": 1, "policy_choose_days": 1,
                    "manager_discretion": 2, "org_encouraged": 1, "org_prepared": 2, "common_in_org": 1, "easy_permission": 2}
    in_between = {**BASE, "age": 29, "remote_share_q4_2020": 20, "remote_share_2021": 30, "hybrid_frequency_now_pct": 20, "required_attendance_share_pct": 80, "org_encouraged": 3, "common_in_org": 3}
    return {"mostly_remote_profile": mostly_remote, "office_based_profile": office_based, "in_between_profile": in_between}


if __name__ == "__main__":
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs" / "example_requests.json").write_text(json.dumps(examples(), indent=2))
    print("wrote docs/example_requests.json (synthetic profiles, not real respondents)")
