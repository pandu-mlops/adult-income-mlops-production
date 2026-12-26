
import json
import mlflow
from pathlib import Path
from mlflow.tracking import MlflowClient

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent

CONFIG_PATH = PROJECT_DIR / "config" / "quality_gate.json"
REPORT_PATH = PROJECT_DIR / "reports" / "model_comparison.json"
OUTPUT_PATH = PROJECT_DIR / "reports" / "quality_gate_report.json"

# Connect to MLflow
mlflow.set_tracking_uri(
    f"sqlite:///{PROJECT_DIR / 'mlflow.db'}"
)

client = MlflowClient()

# Load configuration
with open(CONFIG_PATH, "r") as file:
    config = json.load(file)

# Load evaluation results
with open(REPORT_PATH, "r") as file:
    evaluation_results = json.load(file)

thresholds = config["minimum_thresholds"]
registered_models = config["model_registry"]

validation_report = {
    "test_records": evaluation_results["test_records"],
    "models": {}
}

print("\nStarting Automated Model Quality Gate...\n")

for model_key, registered_name in registered_models.items():

    print("=" * 60)
    print(f"Model: {registered_name}")

    # Verify MLflow registration
    try:
        registered_model = client.get_registered_model(
            registered_name
        )

        version = registered_model.latest_versions[0].version

        print(f"Registered Version: {version}")

    except Exception as error:
        print(f"Registry error: {error}")
        continue

    # Identify evaluation report key
    report_key = {
        "logistic_regression": "LogisticRegression",
        "random_forest": "RandomForest"
    }.get(model_key)

    if report_key is None:
        print("Unknown model configuration.")
        continue

    metrics = evaluation_results["models"][report_key]["metrics"]

    # Compare metrics against thresholds
    checks = {}

    for metric, minimum_value in thresholds.items():

        actual_value = metrics[metric]

        checks[metric] = {
            "actual": actual_value,
            "minimum_required": minimum_value,
            "passed": actual_value >= minimum_value
        }

    # All thresholds must pass
    model_passed = all(
        result["passed"] for result in checks.values()
    )

    status = "PASS" if model_passed else "FAIL"

    validation_report["models"][registered_name] = {
        "version": version,
        "metrics": metrics,
        "checks": checks,
        "quality_gate_status": status
    }

    print("\nQuality Gate Results:")

    for metric, result in checks.items():

        check_status = "PASS" if result["passed"] else "FAIL"

        print(
            f"{metric}: {result['actual']:.4f} "
            f"(minimum: {result['minimum_required']:.2f}) "
            f"-> {check_status}"
        )

    print(f"\nFINAL MODEL STATUS: {status}")

# Save validation report
with open(OUTPUT_PATH, "w") as file:
    json.dump(validation_report, file, indent=4)

print("\nQuality Gate Report saved:")
print(OUTPUT_PATH)

print("\nAutomated Model Quality Gate Completed!")
