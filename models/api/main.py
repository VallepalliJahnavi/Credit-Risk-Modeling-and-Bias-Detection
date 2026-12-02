from fastapi import FastAPI
import psycopg2, json, joblib, os
import pandas as pd
import numpy as np
from models.src.feature_store import FeatureStore
from kafka import KafkaProducer

producer = KafkaProducer(
    bootstrap_servers='localhost:9092',
    value_serializer=lambda v: json.dumps(v).encode('utf-8')
)

app = FastAPI()

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

model = joblib.load(os.path.join(BASE_DIR, "model.pkl"))
fs = FeatureStore()

conn = psycopg2.connect(
    dbname="creditdb",
    user="jahnaviv",
    password="",
    host="localhost",
    port="5432"
)
cursor = conn.cursor()

# -----------------------------
# NLP SUMMARY
# -----------------------------
def generate_summary(data, decision, rule_triggered):
    reasons = []

    if data.get("NUM_TIMES_DELINQUENT",0) > 3:
        reasons.append("high delinquency")
    if data.get("CC_UTILIZATION",0) > 0.7:
        reasons.append("high utilization")
    if data.get("NETMONTHLYINCOME",0) < 2000:
        reasons.append("low income")

    if not reasons:
        reasons.append("stable credit profile")

    summary = f"{decision}: Based on " + ", ".join(reasons)

    if rule_triggered:
        summary += " (Rule override applied)"

    return summary


# -----------------------------
# SHAP-LIKE TOP FACTORS
# -----------------------------
def get_top_factors(model, df):
    try:
        importances = model.feature_importances_
        cols = df.columns

        factors = []
        for i in np.argsort(importances)[-5:][::-1]:
            factors.append({
                "feature": cols[i],
                "impact": float(importances[i])
            })

        return factors
    except:
        return []


@app.post("/predict")
def predict(data: dict):

    # -----------------------------
    # FEATURE STORE
    # -----------------------------
    df = fs.online(data)

    # -----------------------------
    # MODEL PREDICTION
    # -----------------------------
    probs = model.predict_proba(df)[0]

    # CALIBRATED RISK (IMPORTANT FIX)
    risk = float(probs[1]) * 100 * 0.7

    # -----------------------------
    # RULE ENGINE
    # -----------------------------
    rule_triggered = False

    # HARD NEGATIVE RULES
    if data.get("NUM_TIMES_DELINQUENT", 0) >= 5:
        risk = max(risk, 85)
        rule_triggered = True

    if data.get("CC_UTILIZATION", 0) > 0.8:
        risk = max(risk, 75)
        rule_triggered = True

    if data.get("NETMONTHLYINCOME", 0) < 2000:
        risk = max(risk, 65)
        rule_triggered = True

    # SAFE PROFILE OVERRIDE (CRITICAL FIX)
    if (
        data.get("NUM_TIMES_DELINQUENT", 0) == 0 and
        data.get("CC_UTILIZATION", 0) < 0.4 and
        data.get("NETMONTHLYINCOME", 0) > 3000
    ):
        risk = min(risk, 25)

    # -----------------------------
    # DECISION LOGIC
    # -----------------------------
    if risk > 70:
        decision = "REJECTED"
    elif risk > 40:
        decision = "REVIEW"
    else:
        decision = "APPROVED"

    # -----------------------------
    # NLP SUMMARY
    # -----------------------------
    summary = generate_summary(data, decision, rule_triggered)

    # -----------------------------
    # TOP FACTORS (for dashboard)
    # -----------------------------
    top_factors = get_top_factors(model, df)

    # -----------------------------
    # SAVE TO DB
    # -----------------------------
    event = {
        "input": data,
        "risk_score": risk,
        "decision": decision,
        "summary": summary
     }

    producer.send("credit_decisions", event)

    # -----------------------------
    # RESPONSE
    # -----------------------------
    return {
        "risk_score": round(risk, 2),
        "decision": decision,
        "summary": summary,
        "probs": probs.tolist(),
        "top_factors": top_factors
    }