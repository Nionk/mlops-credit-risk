from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class PredictRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "person_age": 32,
                    "person_income": 75000,
                    "person_home_ownership": "MORTGAGE",
                    "person_emp_length": 6.0,
                    "loan_intent": "EDUCATION",
                    "loan_grade": "A",
                    "loan_amnt": 8000,
                    "loan_int_rate": 7.5,
                    "loan_percent_income": 0.11,
                    "cb_person_default_on_file": "N",
                    "cb_person_cred_hist_length": 8,
                }
            ]
        }
    )

    person_age: int = Field(ge=18, le=100)
    person_income: float = Field(gt=0)
    person_home_ownership: Literal["RENT", "OWN", "MORTGAGE", "OTHER"]
    person_emp_length: float | None = Field(default=None, ge=0, le=60)
    loan_intent: Literal[
        "PERSONAL",
        "EDUCATION",
        "MEDICAL",
        "VENTURE",
        "HOMEIMPROVEMENT",
        "DEBTCONSOLIDATION",
    ]
    loan_grade: Literal["A", "B", "C", "D", "E", "F", "G"]
    loan_amnt: float = Field(gt=0)
    loan_int_rate: float | None = Field(default=None, ge=0, le=50)
    loan_percent_income: float = Field(ge=0, le=1)
    cb_person_default_on_file: Literal["Y", "N"]
    cb_person_cred_hist_length: int = Field(ge=0, le=100)


class PredictResponse(BaseModel):
    prediction: int = Field(ge=0, le=1)
    default_probability: float = Field(ge=0.0, le=1.0)
    model_version: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str
