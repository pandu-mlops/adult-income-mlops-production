
import json
from pathlib import Path
from datetime import datetime, timezone

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent

APPROVAL_PATH = (
    PROJECT_DIR / "reports" / "model_approval_report.json"
)

QUALITY_PATH = (
    PROJECT_DIR / "reports" / "quality_gate_report.json"
)

# Load existing reports
with open(APPROVAL_PATH, "r") as file:
    approval_data = json.load(file)

with open(QUALITY_PATH, "r") as file:
    quality_data = json.load(file)

# Approval timestamp
approval_time = datetime.now(timezone.utc).isoformat()

print("\nStarting Local Model Approval...\n")

# Approve both models for demonstration
for model_name, model_data in approval_data["models"].items():

    print("=" * 60)
    print(f"Model: {model_name}")

    # Verify quality gate
    quality_status = quality_data["models"][model_name][
        "quality_gate_status"
    ]

    if quality_status != "PASS":
        print("Approval rejected: Quality Gate did not pass.")
        continue

    if model_data["approval_status"] != "PENDING_MANUAL_APPROVAL":
        print("Model is not pending approval. Skipping.")
        continue

    # Record demonstration approval
    model_data["approval_status"] = "APPROVED_FOR_DEMO"
    model_data["approved_for_demo"] = True
    model_data["approved_at_utc"] = approval_time
    model_data["approval_reason"] = (
        "Approved for local learning and portfolio demonstration."
    )

    # Production remains blocked
    model_data["production_deployment_allowed"] = False

    print("Quality Gate: PASS")
    print("Approval Status: APPROVED_FOR_DEMO")
    print("Production Deployment: NOT ALLOWED")

# Update overall approval report
approval_data["approval_completed"] = True
approval_data["approval_purpose"] = "LOCAL_DEMONSTRATION"
approval_data["production_deployment_allowed"] = False

# Save updated report
with open(APPROVAL_PATH, "w") as file:
    json.dump(approval_data, file, indent=4)

print("\nLocal approval process completed!")
print(f"Approval report: {APPROVAL_PATH}")
print("\nProduction deployment remains blocked.")
