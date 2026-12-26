
import json
import mlflow
from pathlib import Path
from mlflow.tracking import MlflowClient

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent

CONFIG_PATH = PROJECT_DIR / "config" / "quality_gate.json"
REPORT_PATH = PROJECT_DIR / "reports" / "model_comparison.json"

# Connect to MLflow
mlflow.set_tracking_uri(
    f"sqlite:///{PROJECT_DIR / 'mlflow.db'}"
)

client = MlflowClient()

# Load quality gate configuration
with open(CONFIG_PATH, "r") as file:
    config = json.load(file)

# Load evaluation report
with open(REPORT_PATH, "r") as file:
    evaluation_results = json.load(file)

# Registered model mapping
registered_models = config["model_registry"]

print("\nStarting Model Validation...\n")

for model_key, registered_name in registered_models.items():

    print("=" * 60)
    print(f"Model: {registered_name}")

    # Verify model registration
    try:
        registered_model = client.get_registered_model(
            registered_name
        )

        latest_version = registered_model.latest_versions[0]

        print(f"Registered Version: {latest_version.version}")

    except Exception as error:
        print(f"Registry error: {error}")
        continue

    # Get the correct evaluation metrics
    if model_key == "logistic_regression":
        report_key = "LogisticRegression"
    elif model_key == "random_forest":
        report_key = "RandomForest"
    else:
        print("Unknown model configuration.")
        continue

    metrics = evaluation_results["models"][report_key]["metrics"]

    print("\nTest Metrics:")

    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

print("\nModel loading and metric inspection completed!")
