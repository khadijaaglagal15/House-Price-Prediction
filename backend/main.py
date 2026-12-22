
from fastapi import FastAPI
from pathlib import Path
import pandas as pd
import joblib

from backend.shemas import HouseFeatures


# Initialize FastAPI
app = FastAPI(
    title="House Price Prediction API",
    description="Machine Learning API for predicting house prices",
    version="1.0.0"
)


# Load trained model
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "house_price_model.joblib"

model = joblib.load(MODEL_PATH)


@app.get("/")
def home():
    return {
        "message": "Welcome to House Price Prediction API",
        "status": "Running"
    }


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/predict")
def predict_price(house: HouseFeatures):

    features = pd.DataFrame([{
        "OverallQual": house.OverallQual,
        "GrLivArea": house.GrLivArea,
        "GarageCars": house.GarageCars,
        "GarageArea": house.GarageArea,
        "TotalBsmtSF": house.TotalBsmtSF,
        "1stFlrSF": house.FirstFlrSF,
        "FullBath": house.FullBath,
        "TotRmsAbvGrd": house.TotRmsAbvGrd,
        "YearBuilt": house.YearBuilt,
        "YearRemodAdd": house.YearRemodAdd
    }])

    prediction = model.predict(features)[0]

    return {
        "predicted_price": round(float(prediction), 2),
        "currency": "USD"
    }

@app.get("/feature-importance")
def feature_importance():

    feature_names = [
        "OverallQual",
        "GrLivArea",
        "GarageCars",
        "GarageArea",
        "TotalBsmtSF",
        "1stFlrSF",
        "FullBath",
        "TotRmsAbvGrd",
        "YearBuilt",
        "YearRemodAdd"
    ]

    forest = model.named_steps["model"]

    importances = forest.feature_importances_

    results = [
        {
            "feature": name,
            "importance": float(value)
        }
        for name, value in zip(feature_names, importances)
    ]

    results.sort(
        key=lambda item: item["importance"],
        reverse=True
    )

    return {"feature_importance": results}

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

# Keep test data for model evaluation
from pathlib import Path

DATA_PATH = BASE_DIR / "data" / "train.csv"

