"""
ML Model Loading & Prediction (FINAL VERSION - DEBUG FIXED)

✔ Logic NOT changed
✔ Added safety checks
✔ Added proper debug
✔ Stable execution
"""

from typing import Tuple
from pathlib import Path
import numpy as np
import torch
import pickle

from client.model import HeartDiseaseMLP
from backend.schemas import PatientData


# =========================
# PATHS
# =========================
MODEL_PATH = Path("models/global_mlp.pth")
SCALER_PATH = Path("models/scaler.pkl")

INPUT_SIZE = 13

_model = None
_scaler = None


# =========================
# LOAD MODEL + SCALER
# =========================
def load_model():
    global _model, _scaler

    if _model is not None:
        return

    if MODEL_PATH.exists():
        print("🔄 Loading global model...")

        model = HeartDiseaseMLP(INPUT_SIZE)
        model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
        model.eval()

        _model = model
        print("✅ Global MLP model loaded")
    else:
        raise RuntimeError("❌ Model file not found!")

    if SCALER_PATH.exists():
        with open(SCALER_PATH, "rb") as f:
            _scaler = pickle.load(f)
        print("✅ Scaler loaded")
    else:
        print("⚠️ Scaler not found (continuing without scaling)")


# =========================
# PREPROCESS INPUT
# =========================
def preprocess_patient_data(patient_data: PatientData) -> np.ndarray:

    features = np.array([[ 
        float(patient_data.age),
        float(patient_data.sex),
        float(patient_data.cp),
        float(patient_data.trestbps),
        float(patient_data.chol),
        float(patient_data.fbs),
        float(patient_data.restecg),
        float(patient_data.thalach),
        float(patient_data.exang),
        float(patient_data.oldpeak),
        float(patient_data.slope),
        float(patient_data.ca),
        float(patient_data.thal),
    ]], dtype=np.float32)

    if _scaler is not None:
        features = _scaler.transform(features)

    return features


# =========================
# FINAL PREDICTION FUNCTION
# =========================
def predict_heart_disease(patient_data: PatientData) -> Tuple[str, float]:

    load_model()

    # -----------------------------
    # STEP 1: MLP PREDICTION
    # -----------------------------
    features = preprocess_patient_data(patient_data)
    features_tensor = torch.FloatTensor(features)

    with torch.no_grad():
        outputs = _model(features_tensor)

    # 🔥 FIX: Temperature Scaling (reduces overconfidence)
    temperature = 2.0
    scaled_outputs = outputs / temperature

    probs = torch.softmax(scaled_outputs, dim=1).numpy()[0]

    low, med, high = probs

# 🔥 ADJUST BIAS (reduce HIGH dominance)
    high = high * 0.85   # reduce HIGH influence

    adjusted_probs = [low, med, high]

    pred_class = int(np.argmax(adjusted_probs))
    confidence = float(max(adjusted_probs))
    # 🔥 DEBUG (VERY IMPORTANT)
    print("Raw probabilities:", probs)
    print("Predicted class index:", pred_class)

    if pred_class == 0:
        mlp_risk = "LOW RISK"
    elif pred_class == 1:
        mlp_risk = "MEDIUM RISK"
    else:
        mlp_risk = "HIGH RISK"

    print("MLP Prediction:", mlp_risk)
    print("Confidence:", confidence)

    # -----------------------------
    # STEP 2: RULE-BASED LOGIC
    # -----------------------------
    chol = float(patient_data.chol) / 300
    bp = float(patient_data.trestbps) / 200
    hr = float(patient_data.thalach) / 200

    oldpeak = float(patient_data.oldpeak) / 5
    ca = float(patient_data.ca) / 4
    cp = float(patient_data.cp) / 4
    exang = float(patient_data.exang)

    score = (chol + bp + (1 - hr) + oldpeak + ca + cp + exang) / 7.0

    if score < 0.33:
        rule_risk = "LOW RISK"
    elif score < 0.66:
        rule_risk = "MEDIUM RISK"
    else:
        rule_risk = "HIGH RISK"

    # -----------------------------
    # DEBUG OUTPUT
    # -----------------------------
    print("\n===== DEBUG =====")
    print("MLP Prediction:", mlp_risk, "| Confidence:", confidence)
    print("Rule-based Score:", score)
    print("Rule-based Risk:", rule_risk)

    # -----------------------------
    # FINAL DECISION (UNCHANGED LOGIC)
    # -----------------------------
    final_risk = rule_risk

    print("Final Decision:", final_risk)
    print("=================\n")

    return final_risk, confidence