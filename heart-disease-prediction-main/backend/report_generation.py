def generate_medical_report(patient_data, probability, risk_level):

    report = f"""
========================================
      HEART DISEASE RISK REPORT
========================================

Patient Details:
----------------------------------------
Age: {patient_data.age}
Sex: {"Male" if patient_data.sex == 1 else "Female"}

Clinical Parameters:
----------------------------------------
Chest Pain Type: {patient_data.cp}
Cholesterol: {patient_data.chol}
Resting BP: {patient_data.trestbps}
Max Heart Rate: {patient_data.thalach}

----------------------------------------
Prediction Result:
----------------------------------------
Risk Level: {risk_level}
Probability: {round(probability * 100, 2)} %

----------------------------------------
⚠️ Clinical Interpretation:
"""

    # 🔥 Add smart interpretation
    if probability >= 0.7:
        report += "High likelihood of heart disease.\nImmediate consultation recommended.\n"
    elif probability >= 0.4:
        report += "Moderate risk detected.\nFurther diagnostic tests advised.\n"
    else:
        report += "Low risk.\nMaintain healthy lifestyle.\n"

    # 🔥 Add risk factor warnings
    report += "\n⚠️ Risk Factors Detected:\n"

    if patient_data.chol > 240:
        report += "- High Cholesterol\n"
    if patient_data.trestbps > 140:
        report += "- High Blood Pressure\n"
    if patient_data.exang == 1:
        report += "- Exercise-induced Angina\n"

    report += "\n----------------------------------------\n"
    report += "NOTE: This is an AI-assisted prediction.\nConsult a certified doctor for final diagnosis.\n"
    report += "----------------------------------------\n"

    return report