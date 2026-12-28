
import json
from pathlib import Path
from datetime import datetime, timezone

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent

CHAMPION_PATH = (
    PROJECT_DIR / "reports" / "champion_model.json"
)

APPROVAL_PATH = (
    PROJECT_DIR / "reports" / "model_approval_report.json"
)

OUTPUT_PATH = (
    PROJECT_DIR / "reports" / "champion_approval_report.json"
)


def approve_champion():

    print("\nStarting Champion Model Approval...\n")

    # Load champion selection report
    with open(CHAMPION_PATH, "r") as file:
        champion_data = json.load(file)

    # Load existing approval report
    with open(APPROVAL_PATH, "r") as file:
        approval_data = json.load(file)

    # Verify champion selection
    if not champion_data.get("selection_completed"):
        raise RuntimeError("Champion selection is not completed.")

    champion = champion_data["champion"]

    model_name = champion["model_name"]
    version = champion["version"]

    # Verify quality gate
    if champion["quality_gate_status"] != "PASS":
        raise RuntimeError("Champion failed the quality gate.")

    # Verify approval is pending
    model_approval = approval_data["models"].get(model_name)

    if not model_approval:
        raise RuntimeError("Champion not found in approval report.")

    if model_approval["version"] != version:
        raise RuntimeError("Model version mismatch.")

    if model_approval["approval_status"] != "PENDING_MANUAL_APPROVAL":
        raise RuntimeError("Champion is not pending manual approval.")

    # Display champion details
    print("=" * 60)
    print("CHAMPION MODEL DETAILS")
    print("=" * 60)

    print("Model:", model_name)
    print("Version:", version)
    print("F1-score:", champion["metrics"]["f1_score"])
    print("Accuracy:", champion["metrics"]["accuracy"])

    print("\nThis approval is ONLY for portfolio demonstration.")
    print("It does NOT authorize production deployment.")

    # Explicit human confirmation
    decision = input(
        "\nApprove this champion for local demonstration? (yes/no): "
    ).strip().lower()

    if decision != "yes":

        result = {
            "approval_completed": True,
            "model_name": model_name,
            "version": version,
            "approval_status": "REJECTED_BY_USER",
            "production_deployment_allowed": False
        }

        with open(OUTPUT_PATH, "w") as file:
            json.dump(result, file, indent=4)

        print("\nChampion approval rejected.")
        print("Production deployment: NOT ALLOWED")
        print("Report saved:", OUTPUT_PATH)
        return

    # Record approval
    approval_time = datetime.now(timezone.utc).isoformat()

    result = {
        "approval_completed": True,
        "approval_purpose": "LOCAL_PORTFOLIO_DEMONSTRATION",
        "approved_at_utc": approval_time,
        "champion": {
            "model_name": model_name,
            "version": version,
            "approval_status": "APPROVED_FOR_DEMO",
            "quality_gate_status": "PASS",
            "approved_for_demo": True,
            "approval_reason": (
                "Explicitly approved for local learning "
                "and portfolio demonstration."
            ),
            "production_deployment_allowed": False
        },
        "challengers": champion_data["challengers"],
        "production_deployment_allowed": False
    }

    # Save separate champion approval report
    with open(OUTPUT_PATH, "w") as file:
        json.dump(result, file, indent=4)

    print("\n" + "=" * 60)
    print("CHAMPION APPROVAL COMPLETED")
    print("=" * 60)

    print("Approved Model:", model_name)
    print("Version:", version)
    print("Approval Status: APPROVED_FOR_DEMO")
    print("Production Deployment: NOT ALLOWED")

    print("\nApproval report saved:")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    approve_champion()
