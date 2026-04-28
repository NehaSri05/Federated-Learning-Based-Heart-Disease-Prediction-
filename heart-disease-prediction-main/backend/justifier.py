def generate_justification(patient):
    reasons = []

    if patient.chol > 240:
        reasons.append("High cholesterol increases risk of heart disease")

    if patient.trestbps > 140:
        reasons.append("High blood pressure puts strain on the heart")

    if patient.exang == 1:
        reasons.append("Exercise-induced angina indicates heart stress")

    if patient.age > 50:
        reasons.append("Age above 50 increases cardiovascular risk")

    if patient.thalach < 100:
        reasons.append("Low maximum heart rate may indicate poor heart function")

    if patient.oldpeak > 2:
        reasons.append("ST depression (oldpeak) suggests heart issues")

    if not reasons:
        reasons.append("No major clinical risk factors detected")

    return reasons