
from fastapi import FastAPI, HTTPException, Body
import pandas as pd
import joblib

# Create API application
app = FastAPI(
    title="German Housing Rental Price Prediction API",
    description="Machine learning API for estimating German apartment rental prices",
    version="1.0"
)

# Load trained model
model = joblib.load("best_german_rental_model.pkl")

# Get model feature names
features = list(model.feature_names_in_)


@app.get("/")
def home():
    return {
        "message": "German Rental Price Prediction API is running",
        "documentation": "/docs"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": True
    }


@app.get("/metadata")
def metadata():
    return {
        "model_name": "Random Forest",
        "target": "Monthly Base Rent",
        "currency": "EUR",
        "required_features": features
    }


@app.post("/predict")
def predict_rent(property_data: dict = Body(...)):

    # Check required features
    missing_features = [
        feature for feature in features
        if feature not in property_data
    ]

    if missing_features:
        raise HTTPException(
            status_code=400,
            detail={
                "error": "Missing required features",
                "missing_features": missing_features
            }
        )

    try:
        # Arrange input in the correct feature order
        input_data = pd.DataFrame(
            [{feature: property_data[feature] for feature in features}],
            columns=features
        )

        # Generate prediction
        prediction = float(model.predict(input_data)[0])

        return {
            "model": "Random Forest",
            "predicted_monthly_base_rent": round(prediction, 2),
            "currency": "EUR"
        }

    except Exception as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )
