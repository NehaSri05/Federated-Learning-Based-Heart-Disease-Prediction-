"""
FastAPI Application - Heart Disease Prediction API
"""

from fastapi import FastAPI, HTTPException, Depends, status, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sqlalchemy import text
from sqlalchemy.orm import Session
from contextlib import asynccontextmanager
import os
from pydantic import ValidationError

# IMPORTS
from backend.database import get_db, init_db
from backend.schemas import PatientData, PredictionResponse, HealthResponse
from backend.crud import create_prediction
from backend.ml_model import load_model, predict_heart_disease
from backend.explain import load_explainer, get_shap_explanation
from backend.justifier import generate_justification
from backend.report_generation import generate_medical_report


# =========================
# MODEL CHECK
# =========================
def is_model_loaded():
    try:
        from backend.ml_model import _model
        return _model is not None
    except:
        return False


# =========================
# STARTUP
# =========================
@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    print("[OK] Database initialized")

    load_model()
    print("[OK] Model loaded")

    load_explainer()

    yield


app = FastAPI(
    title="Heart Disease Prediction API",
    version="1.0.0",
    lifespan=lifespan
)

# =========================
# FRONTEND SETUP
# =========================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

templates = Jinja2Templates(directory=os.path.join(BASE_DIR, "frontend", "templates"))

app.mount(
    "/static",
    StaticFiles(directory=os.path.join(BASE_DIR, "frontend", "static")),
    name="static"
)

# =========================
# CORS
# =========================
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =========================
# UI ROUTES
# =========================
@app.get("/", response_class=HTMLResponse)
async def root(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/ui/predict", response_class=HTMLResponse)
async def ui_predict(request: Request):
    return templates.TemplateResponse("predict.html", {"request": request})


@app.post("/ui/predict", response_class=HTMLResponse)
async def ui_predict_submit(request: Request, db: Session = Depends(get_db)):

    form = await request.form()
    data = {key: form.get(key) for key in form.keys()}

    try:
        patient_data = PatientData(**data)

        # 🔥 MODEL OUTPUT
        prediction, probability = predict_heart_disease(patient_data)

        # =========================
        # SHAP
        # =========================
        feature_names = [
            "Age", "Sex", "Chest Pain", "BP",
            "Cholesterol", "FBS", "ECG",
            "Max HR", "Exercise Angina",
            "Oldpeak", "Slope", "CA", "Thal"
        ]

        input_data = [[
            patient_data.age,
            patient_data.sex,
            patient_data.cp,
            patient_data.trestbps,
            patient_data.chol,
            patient_data.fbs,
            patient_data.restecg,
            patient_data.thalach,
            patient_data.exang,
            patient_data.oldpeak,
            patient_data.slope,
            patient_data.ca,
            patient_data.thal
        ]]

        shap_explanation = get_shap_explanation(input_data, feature_names)

        # =========================
        # JUSTIFICATION
        # =========================
        justification = generate_justification(patient_data)

        # =========================
        # ✅ FIXED RISK LOGIC (IMPORTANT)
        # =========================
        if prediction == "HIGH RISK":
            risk_level = "High"
            prediction_text = "High risk of heart disease"

        elif prediction == "MEDIUM RISK":
            risk_level = "Medium"
            prediction_text = "Moderate risk of heart disease"

        else:
            risk_level = "Low"
            prediction_text = "Low risk of heart disease"

        # =========================
        # REPORT
        # =========================
        report = generate_medical_report(patient_data, probability, risk_level)

        db_prediction = create_prediction(
            db=db,
            patient_data=patient_data,
            prediction=prediction,
            probability=probability
        )

        return templates.TemplateResponse(
            "result.html",
            {
                "request": request,
                "prediction_text": prediction_text,
                "risk_level": risk_level,
                "probability": round(probability * 100, 2),
                "record_id": db_prediction.id,
                "report": report,
                "shap_explanation": shap_explanation,
                "justification": justification
            }
        )

    except ValidationError:
        return templates.TemplateResponse(
            "predict.html",
            {"request": request, "error": "Invalid input"},
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY
        )

    except Exception as e:
        return templates.TemplateResponse(
            "predict.html",
            {"request": request, "error": str(e)},
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR
        )


# =========================
# HEALTH
# =========================
@app.get("/health", response_model=HealthResponse)
async def health_check(db: Session = Depends(get_db)):

    try:
        db.execute(text("SELECT 1"))
        db_connected = True
    except:
        db_connected = False

    return HealthResponse(
        status="healthy" if db_connected else "degraded",
        model_loaded=is_model_loaded(),
        database_connected=db_connected,
        message="API running"
    )


# =========================
# API PREDICT
# =========================
@app.post("/predict", response_model=PredictionResponse)
async def predict(patient_data: PatientData, db: Session = Depends(get_db)):

    try:
        prediction, probability = predict_heart_disease(patient_data)

        # ✅ FIXED HERE ALSO
        if prediction == "HIGH RISK":
            risk_level = "High"
        elif prediction == "MEDIUM RISK":
            risk_level = "Medium"
        else:
            risk_level = "Low"

        db_prediction = create_prediction(
            db=db,
            patient_data=patient_data,
            prediction=prediction,
            probability=probability
        )

        return PredictionResponse(
            prediction=prediction,
            probability=round(probability, 4),
            prediction_text=risk_level,
            risk_level=risk_level,
            confidence="High",
            explanation=[],
            record_id=db_prediction.id
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))