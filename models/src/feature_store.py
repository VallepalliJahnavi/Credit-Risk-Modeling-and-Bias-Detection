import pandas as pd
import joblib
import os

class FeatureStore:

    def __init__(self):
        BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.cols = joblib.load(os.path.join(BASE_DIR, "feature_columns.pkl"))
        self.means = joblib.load(os.path.join(BASE_DIR, "feature_means.pkl"))

    def transform(self, df):

        # -----------------------------
        # 🔥 EXPLICIT IMPUTATION RULES
        # -----------------------------
        rules = {
            "NETMONTHLYINCOME": 3000,
            "CC_UTILIZATION": 0.3,
            "NUM_TIMES_DELINQUENT": 0,
            "TIME_WITH_CURR_EMPR": 24,
            "ENQ_L12M": 2,
            "ENQ_L3M": 1
        }

        for col, default in rules.items():
            if col not in df.columns:
                df[col] = default
            df[col] = df[col].fillna(default)

        #  FAIRNESS NOTE:
        # No demographic-based imputation (GENDER, MARITAL)
        # → prevents bias introduction

        # -----------------------------
        # ENGINEERED FEATURES
        # -----------------------------
        df["dti"] = df["CC_UTILIZATION"] / (df["NETMONTHLYINCOME"] + 1)
        df["stability"] = df["TIME_WITH_CURR_EMPR"] / 12
        df["credit_stress"] = df["CC_UTILIZATION"] * (1 + df["NUM_TIMES_DELINQUENT"])
        df["risk_velocity"] = df["ENQ_L3M"] / (df["ENQ_L12M"] + 1)

        # ALIGN FEATURES
        for col in self.cols:
            if col not in df.columns:
                df[col] = self.means.get(col, 0)

        df = df[self.cols]
        df = df.apply(pd.to_numeric, errors="coerce").fillna(0)

        return df

    def online(self, data):
        return self.transform(pd.DataFrame([data]))