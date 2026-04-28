"""
Pydantic Schemas for Request/Response Validation
UPDATED: Supports Low / Medium / High Risk + Confidence for Doctor Validation
"""

from pydantic import BaseModel, Field, field_validator, ConfigDict
from typing import Optional, List
from datetime import datetime


# ==============================
# INPUT SCHEMA
# ==============================
class PatientData(BaseModel):
    age: int = Field(..., ge=0, le=120)
    sex: int = Field(..., ge=0, le=1)
    cp: int = Field(..., ge=0, le=3)
    trestbps: int = Field(..., ge=0, le=300)
    chol: int = Field(..., ge=0, le=600)
    fbs: int = Field(..., ge=0, le=1)
    restecg: int = Field(..., ge=0, le=2)
    thalach: int = Field(..., ge=0, le=250)
    exang: int = Field(..., ge=0, le=1)
    oldpeak: float = Field(..., ge=0.0, le=10.0)
    slope: int = Field(..., ge=0, le=2)
    ca: int = Field(..., ge=0, le=3)
    thal: int = Field(..., ge=0, le=3)

    @field_validator('age')
    @classmethod
    def validate_age(cls, v):
        if v < 1 or v > 120:
            raise ValueError("Age must be between 1 and 120 years")
        return v

    @field_validator('trestbps')
    @classmethod
    def validate_bp(cls, v):
        if v < 50 or v > 250:
            raise ValueError("Blood pressure must be between 50–250 mm Hg")
        return v

    @field_validator('chol')
    @classmethod
    def validate_chol(cls, v):
        if v < 100 or v > 600:
            raise ValueError("Cholesterol must be between 100–600 mg/dl")
        return v

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "age": 45,
                "sex": 0,
                "cp": 1,
                "trestbps": 120,
                "chol": 180,
                "fbs": 0,
                "restecg": 1,
                "thalach": 170,
                "exang": 0,
                "oldpeak": 0.2,
                "slope": 2,
                "ca": 0,
                "thal": 2
            }
        }
    )


# ==============================
# PREDICTION RESPONSE
# ==============================
class PredictionResponse(BaseModel):
    # ✅ FIXED (3-class output)
    prediction: int = Field(..., description="0 = Low, 1 = Medium, 2 = High Risk")

    probability: float = Field(..., ge=0.0, le=1.0)

    risk_level: str = Field(..., description="Low / Medium / High")
    prediction_text: str = Field(...)

    confidence: Optional[str] = Field(
        None, description="Low / Medium / High confidence"
    )

    # ⭐ NEW (Doctor-friendly explanation)
    explanation: Optional[List[str]] = Field(
        None, description="List of detected risk factors"
    )

    # ⭐ NEW (Doctor validation status)
    doctor_validated: Optional[bool] = Field(
        False, description="Whether a doctor has validated this prediction"
    )

    record_id: Optional[int] = None

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "prediction": 2,
                "probability": 0.72,
                "risk_level": "High",
                "prediction_text": "High risk of heart disease",
                "confidence": "High confidence",
                "explanation": [
                    "High Cholesterol",
                    "High Blood Pressure"
                ],
                "doctor_validated": False,
                "record_id": 10
            }
        }
    )


# ==============================
# DATABASE RECORD
# ==============================
class PredictionRecord(BaseModel):
    id: int
    age: int
    sex: int
    cp: int
    trestbps: int
    chol: int
    fbs: int
    restecg: int
    thalach: int
    exang: int
    oldpeak: float
    slope: int
    ca: int
    thal: int
    prediction: int
    probability: float
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


# ==============================
# HEALTH RESPONSE
# ==============================
class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    database_connected: bool
    message: str
# ==============================
# DOCTOR VALIDATION REQUEST
# ==============================
class DoctorValidationRequest(BaseModel):
    decision: str = Field(..., description="Approved or Rejected")
    notes: Optional[str] = Field(None, description="Doctor remarks")