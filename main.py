"""FastAPI service: predicts a respondent's preferred post-COVID remote-working share (3 classes).

Run from the project root:   uvicorn app.main:app --reload       Interactive docs: http://127.0.0.1:8000/docs

Responsible use: the model learns from self-reported 2021 survey answers (not nationally representative). It is an aggregate
planning aid. It must NOT be used for decisions about individual employees, and predictions show association, not cause.
"""
import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data_prep import ORG_SIZE_ORDER, TENURE_ORDER, TARGET_LABELS   # noqa: E402

MODEL_PATH, CARD_PATH = ROOT / "models" / "remote_pref_model.joblib", ROOT / "models" / "model_card.json"
state: dict = {}
Likert = Field(..., ge=1, le=5, description="1 = strongly disagree ... 5 = strongly agree")
Pct = Field(..., ge=0, le=100, description="Percent of working time, 0 to 100")


def _allowed(name: str, value: str) -> str:
    allowed = state["card"]["allowed_categories"][name] if "card" in state else None
    if allowed is not None and value not in allowed:
        shown = ", ".join(repr(a) for a in allowed[:6]) + (" ..." if len(allowed) > 6 else "")
        raise ValueError(f"unknown {name} {value!r}; allowed values include {shown} (full list at GET /model-info)")
    return value


class Respondent(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": {
        "age": 38, "industry": "Information Media and Telecommunications", "occupation": "Professionals - ICT Professionals", "household": "Couple with dependent children",
        "metro_regional": "Metro", "tenure": "Between 1 and 5 years", "org_size": "More than 200", "manages_people": False,
        "remote_share_q4_2020": 60, "remote_share_2021": 70, "hybrid_frequency_now_pct": 50, "required_attendance_share_pct": 40,
        "employer_updated_policy": True, "worked_hybrid_day": True, "attendance_policy": "Yes", "supportive_party": "They are about the same",
        "policy_choose_how_much": 3, "policy_choose_days": 4, "manager_discretion": 4, "org_encouraged": 4, "org_prepared": 4, "common_in_org": 4, "easy_permission": 4}})

    age: int = Field(..., ge=18, le=90, description="Age in years (converted to an age group; not stored)")
    industry: str
    occupation: str
    household: str
    metro_regional: Literal["Metro", "Regional"]
    tenure: Literal["Between 6 and 12 months", "Between 1 and 5 years", "More than 5 years"]
    org_size: Literal["I am a sole trader/owner-operator", "Between 1 and 4", "Between 5 and 19", "Between 20 and 199", "More than 200"]
    manages_people: bool
    remote_share_q4_2020: float = Pct
    remote_share_2021: float = Pct
    hybrid_frequency_now_pct: float = Field(..., ge=0, le=100, description="How often they work part of the day remotely and part at the workplace; 0 if they have not")
    required_attendance_share_pct: float = Field(..., ge=0, le=100, description="Share of time the employer requires at the workplace; 0 if there is no requirement")
    employer_updated_policy: bool
    worked_hybrid_day: bool
    attendance_policy: Literal["Yes", "No", "Unsure"] = Field(..., description="Does the employer require workers to be at the workplace some of the time?")
    supportive_party: Literal["My direct manger(s)", "Senior leadership", "They are about the same"]
    policy_choose_how_much: int = Likert
    policy_choose_days: int = Likert
    manager_discretion: int = Likert
    org_encouraged: int = Likert
    org_prepared: int = Likert
    common_in_org: int = Likert
    easy_permission: int = Likert

    @field_validator("industry")
    @classmethod
    def v_industry(cls, v): return _allowed("industry", v)

    @field_validator("occupation")
    @classmethod
    def v_occupation(cls, v): return _allowed("occupation", v)

    @field_validator("household")
    @classmethod
    def v_household(cls, v): return _allowed("household", v)

    @model_validator(mode="after")
    def consistent(self):
        if (self.attendance_policy == "Yes") != (self.required_attendance_share_pct > 0):
            raise ValueError("attendance_policy and required_attendance_share_pct disagree: the share must be above 0 only when attendance_policy is 'Yes'")
        if self.worked_hybrid_day != (self.hybrid_frequency_now_pct > 0):
            raise ValueError("worked_hybrid_day and hybrid_frequency_now_pct disagree: the frequency must be above 0 only when worked_hybrid_day is true")
        return self


class Prediction(BaseModel):
    predicted_class: str
    predicted_label: str
    probabilities: dict[str, float]
    confidence: float
    model_name: str
    model_version: str
    warnings: list[str] = []
    disclaimer: str


def to_row(r: Respondent) -> pd.DataFrame:
    age_group = "18-29" if r.age < 30 else "30-39" if r.age < 40 else "40-49" if r.age < 50 else "50-59" if r.age < 60 else "60+"
    row = {"tenure_rank": float(TENURE_ORDER[r.tenure]), "org_size_rank": float(ORG_SIZE_ORDER[r.org_size]), "age_group": age_group, "industry": r.industry,
           "occupation": r.occupation, "household": r.household, "metro_regional": r.metro_regional, "manages_people": float(r.manages_people),
           "remote_share_q4_2020": r.remote_share_q4_2020, "remote_share_2021": r.remote_share_2021, "hybrid_frequency_now_pct": r.hybrid_frequency_now_pct,
           "required_attendance_share_pct": r.required_attendance_share_pct, "policy_choose_how_much": float(r.policy_choose_how_much),
           "policy_choose_days": float(r.policy_choose_days), "manager_discretion": float(r.manager_discretion), "org_encouraged": float(r.org_encouraged),
           "org_prepared": float(r.org_prepared), "common_in_org": float(r.common_in_org), "easy_permission": float(r.easy_permission),
           "attendance_policy": r.attendance_policy, "supportive_party": r.supportive_party, "employer_updated_policy": float(r.employer_updated_policy),
           "worked_hybrid_day": float(r.worked_hybrid_day)}
    feats = state["card"]["features"]
    return pd.DataFrame([row])[feats["numeric"] + feats["categorical"]]


@asynccontextmanager
async def lifespan(app: FastAPI):
    if MODEL_PATH.exists() and CARD_PATH.exists():
        state["model"], state["card"] = joblib.load(MODEL_PATH), json.loads(CARD_PATH.read_text())
    yield
    state.clear()


app = FastAPI(title="Remote-working preference classifier API", version="1.0.0", lifespan=lifespan,
              description="Predicts a respondent's preferred post-COVID remote-working share (none/minimal, some, majority) from profile, current remote-working experience "
                          "and employer policy (2021 survey). Aggregate planning aid, not for decisions about individual employees.")


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    details = [{"field": ".".join(str(p) for p in e["loc"] if p != "body") or "request", "problem": e["msg"].replace("Value error, ", "")} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"error": "Invalid input - no prediction was made", "details": details})


@app.get("/", include_in_schema=False)
def root(): return RedirectResponse("/docs")


@app.get("/health")
def health(): return {"status": "ok" if "model" in state else "model not loaded", "model_loaded": "model" in state}


@app.get("/model-info")
def model_info():
    if "card" not in state:
        raise HTTPException(status_code=503, detail="Model is not loaded")
    c = state["card"]
    return {k: c[k] for k in ("model_name", "version", "family", "task", "classes", "class_labels", "target_definition", "features", "allowed_categories", "numeric_ranges",
                              "cv_metrics_train_split", "test_metrics", "baseline_test_metrics", "survey", "disclaimer", "created_utc")}


@app.post("/predict", response_model=Prediction)
def predict(r: Respondent):
    if "model" not in state:
        raise HTTPException(status_code=503, detail="Model is not loaded")
    proba = state["model"].predict_proba(to_row(r))[0]
    classes = state["card"]["classes"]; k = int(np.argmax(proba))
    notes = []
    if proba.max() < 0.5:
        notes.append("Low confidence: no class has a probability of at least 50%, so this respondent is close to a boundary between classes.")
    notes.append("Use only for aggregate planning; do not use for decisions about an individual employee.")
    return Prediction(predicted_class=classes[k], predicted_label=TARGET_LABELS[classes[k]], probabilities={c: round(float(p), 4) for c, p in zip(classes, proba)},
                      confidence=round(float(proba.max()), 4), model_name=state["card"]["model_name"], model_version=state["card"]["version"], warnings=notes,
                      disclaimer=state["card"]["disclaimer"])
