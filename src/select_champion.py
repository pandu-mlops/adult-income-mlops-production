
import json
from pathlib import Path
from datetime import datetime, timezone

import mlflow
from mlflow.tracking import MlflowClient


# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent

QUALITY_PATH = (
    PROJECT_DIR / "reports" / "quality_gate_report.json"
)

APPROVAL_PATH = (
    PROJECT_DIR / "reports" / "model_approval_report.json"
)

OUTPUT_PATH = (
    PROJECT_DIR / "reports" / "champion_model.json"
)

# MLflow configuration
mlflow.set_tracking_uri(
    f"sqlite:///{PROJECT_DIR / 'mlflow.db'}"
)

client = MlflowClient()


def select_champion():

    print("\nStarting Champion Model Selection...\n")

    # Load quality report
    with open(QUALITY_PATH, "r") as file:
        quality_data = json.load(file)

    # Load approval report
    with open(APPROVAL_PATH, "r") as file:
        approval_data = json.load(file)

    candidates = []

    # Identify eligible models
    for model_name, model_data in quality_data["models"].items():

        approval = approval_data["models"].get(model_name)

        if model_data["quality_gate_status"] != "PASS":
            print(f"Skipping {model_name}: Quality Gate FAILED.")
            continue

        if not approval or not approval["eligible_for_review"]:
            print(f"Skipping {model_name}: Not eligible for review.")
            continue

        if approval["approval_status"] != "PENDING_MANUAL_APPROVAL":
            print(f"Skipping {model_name}: Not pending approval.")
            continue

        version = str(model_data["version"])

        # Verify registered model version
        try:
            registered_version = client.get_model_version(
                name=model_name,
                version=version
            )

            if registered_version.status != "READY":
                print(f"Skipping {model_name}: Version not READY.")
                continue

        except Exception as error:
            print(f"Registry verification failed: {error}")
            continue

        candidates.append({
            "model_name": model_name,
            "version": int(version),
            "metrics": model_data["metrics"]
        })

    if not candidates:
        raise RuntimeError(
            "No eligible registered models available for selection."
        )

    # Select champion:
    # Primary criterion: F1-score
    # Secondary criterion: Accuracy

    candidates.sort(
        key=lambda item: (
            item["metrics"]["f1_score"],
            item["metrics"]["accuracy"]
        ),
        reverse=True
    )

    champion = candidates[0]

    challengers = candidates[1:]

    selection_time = datetime.now(
        timezone.utc
    ).isoformat()

    # Prepare champion report
    report = {
        "selection_completed": True,
        "selection_timestamp_utc": selection_time,
        "selection_criteria": {
            "primary": "Highest F1-score",
            "secondary": "Highest accuracy",
            "quality_gate_required": True,
            "approval_required": True
        },
        "test_records": quality_data["test_records"],
        "champion": {
            "model_name": champion["model_name"],
            "version": champion["version"],
            "metrics": champion["metrics"],
            "quality_gate_status": "PASS",
            "approval_status": "PENDING_MANUAL_APPROVAL",
            "production_deployment_allowed": False
        },
        "challengers": [
            {
                "model_name": item["model_name"],
                "version": item["version"],
                "metrics": item["metrics"],
                "quality_gate_status": "PASS"
            }
            for item in challengers
        ],
        "production_deployment_allowed": False
    }

    # Save report
    with open(OUTPUT_PATH, "w") as file:
        json.dump(report, file, indent=4)

    print("\n" + "=" * 60)
    print("CHAMPION MODEL SELECTED")
    print("=" * 60)

    print("Model:", champion["model_name"])
    print("Version:", champion["version"])
    print("F1-score:", champion["metrics"]["f1_score"])
    print("Accuracy:", champion["metrics"]["accuracy"])

    print("\nChallenger Models:")

    for item in challengers:
        print(item["model_name"], "Version", item["version"])

    print("\nApproval Status: PENDING_MANUAL_APPROVAL")
    print("Production Deployment: NOT ALLOWED")

    print("\nChampion report saved:")
    print(OUTPUT_PATH)

    print("\nChampion Model Selection Completed!")


if __name__ == "__main__":
    select_champion()
