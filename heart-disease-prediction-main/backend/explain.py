import shap
import numpy as np

explainer = None

# -------------------------
# LOAD EXPLAINER
# -------------------------
def load_explainer(model=None, X_train=None):
    global explainer

    # If model is None → DO NOT crash
    if model is None or X_train is None:
        print("⚠ SHAP disabled (model or data is None)")
        explainer = None
        return

    try:
        # ✅ SAFE VERSION (NO NUMBA ISSUES)
        background = X_train[:50]
        explainer = shap.KernelExplainer(model.predict, background)

        print("✅ SHAP KernelExplainer loaded")

    except Exception as e:
        print(f"⚠ SHAP failed: {e}")
        explainer = None


# -------------------------
# GET SHAP EXPLANATION
# -------------------------
def get_shap_explanation(input_data, feature_names):
    values = input_data[0]

    explanation = []

    # Age
    if values[0] > 50:
        explanation.append("Age is high, increasing cardiovascular risk")

    # Cholesterol
    if values[4] > 240:
        explanation.append("High cholesterol significantly raises heart disease risk")

    # BP
    if values[3] > 140:
        explanation.append("Elevated blood pressure puts strain on the heart")

    # Max HR
    if values[7] < 100:
        explanation.append("Low maximum heart rate may indicate poor cardiac fitness")

    # Exercise Angina
    if values[8] == 1:
        explanation.append("Exercise-induced angina is a strong indicator of heart stress")

    # Oldpeak
    if values[9] > 2:
        explanation.append("ST depression (oldpeak) suggests possible heart complications")

    # CA
    if values[11] > 1:
        explanation.append("Multiple blocked vessels increase heart disease probability")

    # Fallback
    if not explanation:
        explanation.append("All parameters are within normal range")

    return explanation