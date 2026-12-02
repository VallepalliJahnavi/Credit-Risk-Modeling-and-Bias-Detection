import pandas as pd
from sklearn.preprocessing import LabelEncoder

def preprocess(df):
    df.drop(columns=["PROSPECTID"], inplace=True, errors='ignore')
    for c in ["MARITALSTATUS","EDUCATION","GENDER"]:
        df[c] = LabelEncoder().fit_transform(df[c].astype(str))
    return df.fillna(df.median(numeric_only=True))