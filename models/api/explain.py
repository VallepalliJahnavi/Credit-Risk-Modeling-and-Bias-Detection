import shap, pandas as pd
from fastapi import FastAPI
from models.src.model_registry import ModelRegistry

app = FastAPI()
model = ModelRegistry().load()
explainer = shap.Explainer(model)

@app.post("/explain")
def explain(data: dict):
    df = pd.DataFrame([data])
    sv = explainer(df)
    return {"values":sv.values.tolist()}