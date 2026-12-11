import copy
import sys
from pathlib import Path
import numpy as np
import pytest
from fastapi.testclient import TestClient
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.main import app, state, to_row
from app.main import Respondent
from scripts.make_example_request import examples

EX = examples()


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health"); assert r.status_code == 200 and r.json()["model_loaded"] is True


def test_model_info(client):
    b = client.get("/model-info").json()
    assert b["classes"] == ["none_or_minimal", "some", "majority"] and "occupation" in b["allowed_categories"] and "accuracy" in b["test_metrics"] and "disclaimer" in b


@pytest.mark.parametrize("name", list(EX))
def test_valid_profiles_return_a_structured_prediction(client, name):
    r = client.post("/predict", json=EX[name]); b = r.json()
    assert r.status_code == 200
    assert b["predicted_class"] in ["none_or_minimal", "some", "majority"] and abs(sum(b["probabilities"].values()) - 1) < 1e-3
    assert b["confidence"] == max(b["probabilities"].values()) and "disclaimer" in b and any("individual" in w for w in b["warnings"])


def test_api_prediction_equals_the_model_called_directly(client):
    r = client.post("/predict", json=EX["in_between_profile"]).json()
    direct = state["model"].predict_proba(to_row(Respondent(**EX["in_between_profile"])))[0]
    assert np.allclose([r["probabilities"][c] for c in state["card"]["classes"]], direct, atol=1e-3)


def test_the_profiles_behave_sensibly(client):
    remote = client.post("/predict", json=EX["mostly_remote_profile"]).json()["probabilities"]
    office = client.post("/predict", json=EX["office_based_profile"]).json()["probabilities"]
    assert remote["majority"] > office["majority"] and office["none_or_minimal"] > remote["none_or_minimal"]


def _bad(mut):
    p = copy.deepcopy(EX["mostly_remote_profile"]); mut(p); return p


@pytest.mark.parametrize("name,mut", [
    ("unknown industry", lambda p: p.__setitem__("industry", "Space Mining")),
    ("unknown occupation", lambda p: p.__setitem__("occupation", "Professionals")),
    ("unknown household", lambda p: p.__setitem__("household", "Castle")),
    ("age too low", lambda p: p.__setitem__("age", 12)),
    ("age too high", lambda p: p.__setitem__("age", 140)),
    ("share above 100", lambda p: p.__setitem__("remote_share_2021", 150)),
    ("negative share", lambda p: p.__setitem__("remote_share_q4_2020", -5)),
    ("likert 6", lambda p: p.__setitem__("org_encouraged", 6)),
    ("likert 0", lambda p: p.__setitem__("easy_permission", 0)),
    ("bad tenure", lambda p: p.__setitem__("tenure", "Forever")),
    ("bad org size", lambda p: p.__setitem__("org_size", "Huge")),
    ("bad metro value", lambda p: p.__setitem__("metro_regional", "Rural")),
    ("text instead of number", lambda p: p.__setitem__("remote_share_2021", "lots")),
    ("missing field", lambda p: p.pop("industry")),
    ("missing likert", lambda p: p.pop("org_prepared")),
    ("attendance inconsistent (policy No, share > 0)", lambda p: p.__setitem__("attendance_policy", "No")),
    ("attendance inconsistent (policy Yes, share 0)", lambda p: p.__setitem__("required_attendance_share_pct", 0)),
    ("hybrid inconsistent (never worked hybrid, frequency > 0)", lambda p: p.__setitem__("worked_hybrid_day", False)),
    ("hybrid inconsistent (worked hybrid, frequency 0)", lambda p: p.__setitem__("hybrid_frequency_now_pct", 0)),
    ("empty body", lambda p: [p.pop(k) for k in list(p)]),
])
def test_invalid_input_returns_422_and_no_prediction(client, name, mut):
    r = client.post("/predict", json=_bad(mut)); b = r.json()
    assert r.status_code == 422, name
    assert b["error"].startswith("Invalid input") and len(b["details"]) >= 1 and "predicted_class" not in b
