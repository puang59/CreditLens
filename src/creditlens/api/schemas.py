"""Request / response models for the API.

LoanApplication mirrors the 30 inputs of the exported serving model (artifacts/metadata.json);
tests/test_api.py checks the two never drift apart. Fields that can be missing in the training
data are optional and are imputed exactly as in training when omitted.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

DAYS_EMPLOYED_NOT_EMPLOYED = 365243  # the source data's code for pensioners / unemployed

EXAMPLE_APPLICATION = {
    "EXT_SOURCE_1": None,
    "EXT_SOURCE_2": 0.5659,
    "EXT_SOURCE_3": 0.5353,
    "AMT_ANNUITY": 24885.0,
    "AMT_CREDIT": 512446.5,
    "AMT_GOODS_PRICE": 450000.0,
    "NAME_EDUCATION_TYPE": "Secondary / secondary special",
    "NAME_FAMILY_STATUS": "Married",
    "DAYS_ID_PUBLISH": -3257,
    "ORGANIZATION_TYPE": "Business Entity Type 3",
    "OWN_CAR_AGE": None,
    "DAYS_EMPLOYED": -1211,
    "DAYS_BIRTH": -15740,
    "OCCUPATION_TYPE": "Laborers",
    "FLAG_OWN_CAR": "N",
    "REGION_POPULATION_RELATIVE": 0.0189,
    "FLAG_DOCUMENT_3": 1,
    "AMT_INCOME_TOTAL": 147600.0,
    "FLAG_WORK_PHONE": 0,
    "DAYS_LAST_PHONE_CHANGE": -757,
    "REGION_RATING_CLIENT_W_CITY": 2,
    "NAME_INCOME_TYPE": "Working",
    "WEEKDAY_APPR_PROCESS_START": "TUESDAY",
    "AMT_REQ_CREDIT_BUREAU_QRT": 0,
    "DAYS_REGISTRATION": -4503.0,
    "HOUR_APPR_PROCESS_START": 12,
    "FLAG_PHONE": 0,
    "REG_CITY_NOT_LIVE_CITY": 0,
    "DEF_60_CNT_SOCIAL_CIRCLE": 0,
    "WALLSMATERIAL_MODE": "Panel",
}

Flag = Literal[0, 1]
Weekday = Literal["MONDAY", "TUESDAY", "WEDNESDAY", "THURSDAY", "FRIDAY", "SATURDAY", "SUNDAY"]


class LoanApplication(BaseModel):
    """One loan application (application-form fields only; DAYS_* are days before applying)."""

    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": EXAMPLE_APPLICATION})

    # External credit scores, normalised to [0, 1]
    EXT_SOURCE_1: float | None = Field(None, ge=0, le=1, description="External score 1")
    EXT_SOURCE_2: float | None = Field(None, ge=0, le=1, description="External score 2")
    EXT_SOURCE_3: float | None = Field(None, ge=0, le=1, description="External score 3")

    # Money
    AMT_INCOME_TOTAL: float = Field(..., gt=0, description="Annual income")
    AMT_CREDIT: float = Field(..., gt=0, description="Loan amount")
    AMT_ANNUITY: float | None = Field(None, gt=0, description="Loan annuity (periodic payment)")
    AMT_GOODS_PRICE: float | None = Field(None, gt=0, description="Price of the goods financed")

    # Time (negative = days before the application)
    DAYS_BIRTH: int = Field(..., lt=0, description="Age in days, negative (e.g. -12000 = 32.9 y)")
    DAYS_EMPLOYED: int = Field(
        ..., description="Days employed, negative; 365243 means not employed (pensioner etc.)"
    )
    DAYS_ID_PUBLISH: int = Field(..., le=0, description="Days since the ID document was issued")
    DAYS_REGISTRATION: float = Field(..., le=0, description="Days since registration changed")
    DAYS_LAST_PHONE_CHANGE: int = Field(..., le=0, description="Days since the phone changed")
    OWN_CAR_AGE: int | None = Field(None, ge=0, le=100, description="Age of own car in years")

    # Categories (unseen values are accepted and treated as 'infrequent')
    NAME_EDUCATION_TYPE: str = Field(..., min_length=1, max_length=100)
    NAME_FAMILY_STATUS: str = Field(..., min_length=1, max_length=100)
    NAME_INCOME_TYPE: str = Field(..., min_length=1, max_length=100)
    ORGANIZATION_TYPE: str = Field(..., min_length=1, max_length=100)
    OCCUPATION_TYPE: str | None = Field(None, min_length=1, max_length=100)
    WALLSMATERIAL_MODE: str | None = Field(None, min_length=1, max_length=100)
    FLAG_OWN_CAR: Literal["Y", "N"]
    WEEKDAY_APPR_PROCESS_START: Weekday

    # Flags and small counts
    FLAG_DOCUMENT_3: Flag
    FLAG_WORK_PHONE: Flag
    FLAG_PHONE: Flag
    REG_CITY_NOT_LIVE_CITY: Flag
    REGION_RATING_CLIENT_W_CITY: Literal[1, 2, 3]
    REGION_POPULATION_RELATIVE: float = Field(..., gt=0, le=1)
    HOUR_APPR_PROCESS_START: int = Field(..., ge=0, le=23)
    AMT_REQ_CREDIT_BUREAU_QRT: int | None = Field(None, ge=0)
    DEF_60_CNT_SOCIAL_CIRCLE: int | None = Field(None, ge=0)

    @field_validator("DAYS_EMPLOYED")
    @classmethod
    def _days_employed(cls, v: int) -> int:
        """Negative day count, or the dataset's 'not employed' code."""
        if v > 0 and v != DAYS_EMPLOYED_NOT_EMPLOYED:
            raise ValueError(f"must be <= 0, or {DAYS_EMPLOYED_NOT_EMPLOYED} for 'not employed'")
        return v


class ReasonCode(BaseModel):
    """One factor that pushed the PD up (impact in log-odds)."""

    feature: str
    impact: float


class PredictionResponse(BaseModel):
    """Score for one application."""

    request_id: str
    probability_of_default: float = Field(..., ge=0, le=1)
    decision: Literal["APPROVE", "REVIEW", "REJECT"]
    reasons: list[ReasonCode]
    model_version: str


class BatchRequest(BaseModel):
    """Up to 1000 applications."""

    model_config = ConfigDict(extra="forbid")

    applications: list[LoanApplication] = Field(..., min_length=1, max_length=1000)


class BatchResponse(BaseModel):
    """Scores in the same order as the request."""

    request_id: str
    model_version: str
    predictions: list[PredictionResponse]


class ModelInfo(BaseModel):
    """What the service is running and how it decides."""

    model_config = ConfigDict(protected_namespaces=())

    model_version: str
    trained_at: str | None = None
    git_sha: str | None = None
    threshold: float
    band: list[float]
    costs: dict[str, float] | None = None
    test_metrics: dict | None = None
    serving_tradeoff: dict | None = None
    input_fields: list[dict]
