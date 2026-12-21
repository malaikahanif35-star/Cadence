from fastapi.middleware.cors import CORSMiddleware
from fastapi import FastAPI
from pydantic import BaseModel, Field
import joblib
import pandas as pd
from pathlib import Path

app = FastAPI(
    title="Cadence Maternal Health Risk Predictor"
)

#adding CORSE
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load trained ML model
MODEL_PATH = Path(__file__).parent / "cadence_model.joblib"
model = joblib.load(MODEL_PATH)


# Input schema
class HealthData(BaseModel):
    Age: float = Field(gt=0)
    SystolicBP: float = Field(gt=0)
    DiastolicBP: float = Field(gt=0)
    BS: float = Field(gt=0)
    BodyTemp: float = Field(gt=0)
    HeartRate: float = Field(gt=0)


# Output schema
class PredictionResponse(BaseModel):
    message: str
    prediction: str
    status: str


@app.get("/")
def home():
    return {
        "message": "Cadence Backend is running!"
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(data: HealthData):

    input_data = pd.DataFrame([{
        "Age": data.Age,
        "SystolicBP": data.SystolicBP,
        "DiastolicBP": data.DiastolicBP,
        "BS": data.BS,
        "BodyTemp": data.BodyTemp,
        "HeartRate": data.HeartRate
    }])

    prediction = model.predict(input_data)[0]

    return {
        "message": "Prediction generated successfully",
        "prediction": str(prediction),
        "status": "Actual ML model prediction"
    }
