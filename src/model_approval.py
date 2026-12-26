
import json
from pathlib import Path

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent

QUALITY_REPORT = (
    PROJECT_DIR / "reports" / "quality_gate_report.json"
)

APPROVAL_REPORT = (
    PROJECT_DIR / "reports" / "model_approval_report.json"
)

# Load quality gate results
with open(QUALITY_REPORT, "r") as file:
    quality_data = json.load(file)

approval_report = {
    "approval_required": True,
    "production_deployment_allowed": False,
    "models": {}
}

print("\nStarting Model Approval Control...\n")

for model_name, model_data in quality_data["models"].items():

    quality_status = model_data["quality_gate_status"]

    if quality_status == "PASS":

        approval_status = "PENDING_MANUAL_APPROVAL"
        eligible = True

    else:

        approval_status = "REJECTED_BY_QUALITY_GATE"
        eligible = False

    approval_report["models"][model_name] = {
        "version": model_data["version"],
        "quality_gate_status": quality_status,
        "eligible_for_review": eligible,
        "approval_status": approval_status,
        "production_deployment_allowed": False
    }

    print(f"Model: {model_name}")
    print(f"Quality Gate: {quality_status}")
    print(f"Approval Status: {approval_status}")
    print("Production Deployment: NOT ALLOWED")
    print("-" * 60)

# Save approval report
with open(APPROVAL_REPORT, "w") as file:
    json.dump(approval_report, file, indent=4)

print("\nApproval report saved:")
print(APPROVAL_REPORT)

print("\nManual approval is required before deployment.")
