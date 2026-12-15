"""Pydantic request/response contracts for the BankPredict API."""

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

Job = Literal[
    "admin.",
    "blue-collar",
    "entrepreneur",
    "housemaid",
    "management",
    "retired",
    "self-employed",
    "services",
    "student",
    "technician",
    "unemployed",
    "unknown",
]
Marital = Literal["divorced", "married", "single", "unknown"]
Education = Literal[
    "basic.4y",
    "basic.6y",
    "basic.9y",
    "high.school",
    "illiterate",
    "professional.course",
    "university.degree",
    "unknown",
]
TriState = Literal["no", "yes", "unknown"]
YesNo = Literal["no", "yes"]
Contact = Literal["cellular", "telephone"]
Month = Literal["mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
DayOfWeek = Literal["mon", "tue", "wed", "thu", "fri"]
Poutcome = Literal["failure", "nonexistent", "success"]


class PredictionRequest(BaseModel):
    """The 19 features used by the saved preprocessing pipeline.

    `duration` and `campaign` are rejected on purpose: they are not known
    before the call and were excluded from the training data.
    """

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    # Which of the four models scores this customer (see GET /api/models).
    model: Optional[str] = Field(
        None,
        description="Model key: random_forest, logistic_regression, svm_binary "
                    "or svm_oneclass. Defaults to random_forest.",
    )

    # Personal information
    age: int = Field(..., ge=17, le=100, description="Customer age in years")
    job: Job
    marital: Marital
    education: Education

    # Financial situation (part of the original UCI features)
    default: TriState = Field(..., description="Has credit in default?")
    housing: TriState = Field(..., description="Has housing loan?")
    loan: TriState = Field(..., description="Has personal loan?")

    # Contact information
    contact: Contact
    month: Month = Field(..., description="Month of the last contact")
    day_of_week: DayOfWeek

    # Previous campaign information
    pdays: Optional[int] = Field(
        None,
        ge=0,
        le=999,
        description="Days since the previous contact (null when never contacted)",
    )
    previous: int = Field(..., ge=0, le=50, description="Number of contacts before this campaign")
    poutcome: Poutcome = Field(..., description="Outcome of the previous campaign")
    previously_contacted: Literal[0, 1]

    # Economic indicators
    emp_var_rate: float = Field(..., alias="emp.var.rate", ge=-10, le=10)
    cons_price_idx: float = Field(..., alias="cons.price.idx", ge=80, le=110)
    cons_conf_idx: float = Field(..., alias="cons.conf.idx", ge=-70, le=10)
    euribor3m: float = Field(..., ge=-5, le=15)
    nr_employed: float = Field(..., alias="nr.employed", ge=1000, le=10000)

    @model_validator(mode="after")
    def check_previous_contact_consistency(self) -> "PredictionRequest":
        if self.previously_contacted == 0 and self.pdays is not None:
            raise ValueError(
                "pdays must be null when previously_contacted is 0 "
                "(never contacted before this campaign)."
            )
        if self.previously_contacted == 1:
            if self.pdays is None:
                raise ValueError(
                    "pdays is required when previously_contacted is 1."
                )
            if self.pdays >= 999:
                raise ValueError(
                    "pdays must be lower than 999: 999 is the sentinel for "
                    "'never contacted' and is encoded as previously_contacted = 0."
                )
        return self


class PredictionResponse(BaseModel):
    prediction: int
    predicted_label: Literal["yes", "no"]
    model_name: str
    model_key: Optional[str] = None
    kind: Optional[str] = None
    probability: Optional[float] = None
    decision_score: Optional[float] = None


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    api_available: bool = True
    model_loaded: bool
    preprocessor_loaded: bool
    model_detail: str


class ModelInfoResponse(BaseModel):
    model_key: Optional[str] = None
    label: Optional[str] = None
    kind: Optional[str] = None
    model_name: Optional[str]
    model_version: Optional[str]
    model_loaded: bool
    preprocessor_loaded: bool
    model_path: str
    preprocessor_path: str
    model_file_modified_at: Optional[str]
    trained_at: Optional[str]
    supports_probability: bool
    probability_method: Optional[str]
    calibrated_probabilities: bool
    probability_supported: bool
    decision_threshold: Optional[float] = None
    ml_libraries: dict
    features: list
    feature_count: int
    evaluation_status: Optional[str]
    evaluation_metrics_available: list
    messages: list


class PredictionHistoryItem(BaseModel):
    id: int
    created_at: str
    prediction: int
    predicted_label: str
    model_name: str
    probability: Optional[float]
    input: dict


class PredictionHistoryPage(BaseModel):
    items: list[PredictionHistoryItem]
    total: int
    limit: int
    offset: int


class DeleteResponse(BaseModel):
    deleted: int
