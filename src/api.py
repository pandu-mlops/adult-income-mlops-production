
import json
import os
from pathlib import Path
from typing import Literal

import mlflow
import mlflow.sklearn
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from mlflow.tracking import MlflowClient


# --------------------------------------------------
# 1. Project configuration
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

APPROVAL_PATH = PROJECT_DIR / "reports" / "champion_approval_report.json"

DOCKER_MODE = os.getenv("DOCKER_MODE", "0") == "1"

DOCKER_MODEL_PATH = PROJECT_DIR / "docker_model"

MODEL = None
MODEL_NAME = None
MODEL_VERSION = None

FEATURE_COLUMNS = [
    "age",
    "education_num",
    "hours_per_week",
    "capital_gain",
    "capital_loss",
    "sex_male",
    "is_married"
]


# --------------------------------------------------
# 2. FastAPI application
# --------------------------------------------------

app = FastAPI(
    title="Adult Income Prediction API",
    description="Prediction API using the approved MLflow champion model.",
    version="1.0.0"
)


# --------------------------------------------------
# 3. Input validation
# --------------------------------------------------

class PredictionInput(BaseModel):

    age: int = Field(ge=0)
    education_num: int = Field(ge=0)
    hours_per_week: int = Field(ge=0)
    capital_gain: int = Field(ge=0)
    capital_loss: int = Field(ge=0)

    sex_male: Literal[0, 1]
    is_married: Literal[0, 1]


# --------------------------------------------------
# 4. Load approved champion model
# --------------------------------------------------

def load_champion_model():

    global MODEL, MODEL_NAME, MODEL_VERSION

    print("\nChecking champion approval...")

    if not APPROVAL_PATH.exists():
        raise RuntimeError("Champion approval report not found.")

    with open(APPROVAL_PATH, "r") as file:
        approval_data = json.load(file)

    if approval_data.get("approval_completed") is not True:
        raise RuntimeError("Champion approval is incomplete.")

    if approval_data.get("approval_purpose") != (
        "LOCAL_PORTFOLIO_DEMONSTRATION"
    ):
        raise RuntimeError("Invalid approval purpose.")

    if approval_data.get("production_deployment_allowed") is not False:
        raise RuntimeError("Production deployment must remain disabled.")

    champion = approval_data.get("champion", {})

    if champion.get("approval_status") != "APPROVED_FOR_DEMO":
        raise RuntimeError("Champion is not approved for demonstration.")

    if champion.get("approved_for_demo") is not True:
        raise RuntimeError("Demonstration approval is missing.")

    if champion.get("production_deployment_allowed") is not False:
        raise RuntimeError("Production deployment must remain disabled.")

    MODEL_NAME = champion["model_name"]
    MODEL_VERSION = str(champion["version"])

    # Docker loads the portable copy.
    if DOCKER_MODE:

        if not DOCKER_MODEL_PATH.exists():
            raise RuntimeError("Docker model directory not found.")

        MODEL = mlflow.sklearn.load_model(str(DOCKER_MODEL_PATH))

        print("Loading portable Docker model.")

    # Windows continues using the original MLflow Registry.
    else:

        tracking_uri = f"sqlite:///{PROJECT_DIR / 'mlflow.db'}"
        mlflow.set_tracking_uri(tracking_uri)

        client = MlflowClient()

        registered_version = client.get_model_version(
            MODEL_NAME,
            MODEL_VERSION
        )

        if registered_version.status != "READY":
            raise RuntimeError("Registered model version is not READY.")

        model_uri = f"models:/{MODEL_NAME}/{MODEL_VERSION}"

        MODEL = mlflow.sklearn.load_model(model_uri)

        print("Loading model from MLflow Registry.")

    if not hasattr(MODEL, "predict_proba"):
        raise RuntimeError(
            "Loaded Scikit-learn model does not support predict_proba."
        )

    print("\nChampion model loaded successfully!")
    print("Model:", MODEL_NAME)
    print("Version:", MODEL_VERSION)
    print("Model type:", type(MODEL))


# --------------------------------------------------
# 5. Application startup
# --------------------------------------------------

@app.on_event("startup")
def startup_event():

    load_champion_model()


# --------------------------------------------------
# 6. Root endpoint
# --------------------------------------------------

@app.get("/")
def home():

    return {
        "message": "Adult Income Prediction API",
        "model": MODEL_NAME,
        "version": MODEL_VERSION,
        "status": "running"
    }


# --------------------------------------------------
# 7. Health endpoint
# --------------------------------------------------

@app.get("/health")
def health():

    if MODEL is None:
        raise HTTPException(
            status_code=503,
            detail="Champion model is not loaded."
        )

    return {
        "status": "healthy",
        "model_loaded": True,
        "model": MODEL_NAME,
        "version": MODEL_VERSION
    }


# --------------------------------------------------
# 8. Prediction endpoint
# --------------------------------------------------

@app.post("/predict")
def predict(data: PredictionInput):

    if MODEL is None:
        raise HTTPException(
            status_code=503,
            detail="Champion model is not available."
        )

    try:

        input_data = data.model_dump()

        input_df = pd.DataFrame(
            [[input_data[column] for column in FEATURE_COLUMNS]],
            columns=FEATURE_COLUMNS
        )

        prediction = int(MODEL.predict(input_df)[0])

        probabilities = MODEL.predict_proba(input_df)[0]

        probability_above_50k = float(probabilities[1])

        return {
            "model": MODEL_NAME,
            "version": MODEL_VERSION,
            "prediction": prediction,
            "income_category": (
                ">50K" if prediction == 1 else "<=50K"
            ),
            "probability_above_50k": probability_above_50k
        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


# --------------------------------------------------
# 9. Optional direct execution
# --------------------------------------------------

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000
    )