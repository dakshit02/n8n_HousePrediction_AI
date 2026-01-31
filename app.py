import pickle
import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

# =========================
# Load trained model
# =========================
MODEL_PATH = "house_price_model.pkl"

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

# =========================
# FastAPI app
# =========================
app = FastAPI(title="House Price Prediction API")

# =========================
# Input Schema
# =========================
class HouseInput(BaseModel):
    area: int
    bedrooms: int
    bathrooms: int
    stories: int
    mainroad: str
    guestroom: str
    basement: str
    hotwaterheating: str
    airconditioning: str
    parking: int
    prefarea: str
    furnishingstatus: str

# =========================
# Prediction Endpoint
# =========================
@app.post("/predict")
def predict_price(data: HouseInput):

    input_df = pd.DataFrame([{
        "area": data.area,
        "bedrooms": data.bedrooms,
        "bathrooms": data.bathrooms,
        "stories": data.stories,
        "mainroad": data.mainroad,
        "guestroom": data.guestroom,
        "basement": data.basement,
        "hotwaterheating": data.hotwaterheating,
        "airconditioning": data.airconditioning,
        "parking": data.parking,
        "prefarea": data.prefarea,
        "furnishingstatus": data.furnishingstatus
    }])

    prediction = model.predict(input_df)[0]

    # If you used log1p during training, uncomment this
    # prediction = np.expm1(prediction)

    return {
        "predicted_price": float(round(prediction, 2))
    }

# =========================
# Health Check
# =========================
@app.get("/")
def health():
    return {"status": "API is running"}
