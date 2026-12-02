import pandas as pd
import numpy as np
import joblib
import os

from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from scipy.stats import ks_2samp


# -----------------------------
# LOAD DATA
# -----------------------------
df = pd.read_excel("data/raw_data.xlsx")

df.columns = (
    df.columns
    .str.strip()
    .str.upper()
    .str.replace(" ", "_")
)

print("Columns:", df.columns.tolist())


# -----------------------------
# ENCODE CATEGORICALS
# -----------------------------
for col in ["MARITALSTATUS", "EDUCATION", "GENDER"]:
    if col in df.columns:
        df[col] = LabelEncoder().fit_transform(df[col].astype(str))


# -----------------------------
# CLEAN
# -----------------------------
if "PROSPECTID" in df.columns:
    df.drop(columns=["PROSPECTID"], inplace=True)

df = df.fillna(df.median(numeric_only=True))


# -----------------------------
# TARGET
# -----------------------------
if "APPROVED_FLAG" not in df.columns:
    raise ValueError("Target column APPROVED_FLAG not found!")

le = LabelEncoder()
y = le.fit_transform(df["APPROVED_FLAG"])

print("Unique target classes:", np.unique(y))


# -----------------------------
# FEATURES
# -----------------------------
X = df.drop(columns=["APPROVED_FLAG", "CREDIT_SCORE"], errors="ignore")
X = X.select_dtypes(exclude=["object"])

print("Final features shape:", X.shape)


# -----------------------------
# SPLIT
# -----------------------------
Xtr, Xte, ytr, yte = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)


# -----------------------------
# HANDLE CLASS IMBALANCE
# -----------------------------
classes = np.unique(y)
weights = compute_class_weight("balanced", classes=classes, y=y)
class_weights = dict(zip(classes, weights))

print("Class weights:", class_weights)

sample_weights = np.array([class_weights[label] for label in ytr])


# -----------------------------
# MODEL
# -----------------------------
model = XGBClassifier(
    n_estimators=500,
    max_depth=8,
    learning_rate=0.1,
    subsample=0.9,
    colsample_bytree=0.9
)

model.fit(Xtr, ytr, sample_weight=sample_weights)

print("Unique predictions:", np.unique(model.predict(Xte)))


# -----------------------------
# KS SCORE 
# -----------------------------
probs = model.predict_proba(Xte)

# Define risky vs safe
# P1=0, P2=1 (safe)
# P3=2, P4=3 (risky)
risk_probs = probs[:, 2] + probs[:, 3]

# Create binary target for KS
y_binary = np.where(yte >= 2, 1, 0)

# Compute KS
ks = ks_2samp(
    risk_probs[y_binary == 1],
    risk_probs[y_binary == 0]
).statistic

print("KS Score:", round(ks, 4))


# -----------------------------
# SAVE MODEL + FEATURES
# -----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

joblib.dump(model, os.path.join(BASE_DIR, "model.pkl"))
joblib.dump(X.columns.tolist(), os.path.join(BASE_DIR, "feature_columns.pkl"))
joblib.dump(X.mean().to_dict(), os.path.join(BASE_DIR, "feature_means.pkl"))

print("Model + feature schema saved successfully")