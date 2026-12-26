
import json
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

CONFIG_PATH = PROJECT_DIR / "config" / "quality_gate.json"
REPORT_PATH = PROJECT_DIR / "reports" / "model_comparison.json"
OUTPUT_PATH = PROJECT_DIR / "reports" / "ci_quality_gate_report.json"

print("\nStarting GitHub Actions Model Quality Gate...\n")

# Load quality-gate configuration
with open(CONFIG_PATH, "r") as file:
    config = json.load(file)

# Load model evaluation results
with open(REPORT_PATH, "r") as file:
    evaluation_results = json.load(file)

thresholds = config["minimum_thresholds"]

model_names = {
    "LogisticRegression": "AdultIncomeLogisticRegression",
    "RandomForest": "AdultIncomeRandomForest"
}

validation_report = {
    "test_records": evaluation_results["test_records"],
    "models": {},
    "quality_gate_status": "PASS"
}

# Validate both models
for report_key, registered_name in model_names.items():

    print("=" * 60)
    print(f"Model: {registered_name}")

    if report_key not in evaluation_results["models"]:
        print("ERROR: Model evaluation results not found.")
        sys.exit(1)

    metrics = evaluation_results["models"][report_key]["metrics"]

    checks = {}

    for metric, minimum_value in thresholds.items():

        if metric not in metrics:
            print(f"ERROR: Missing metric: {metric}")
            sys.exit(1)

        actual_value = metrics[metric]

        passed = actual_value >= minimum_value

        checks[metric] = {
            "actual": actual_value,
            "minimum_required": minimum_value,
            "passed": passed
        }

        status = "PASS" if passed else "FAIL"

        print(
            f"{metric}: {actual_value:.4f} "
            f"(minimum: {minimum_value:.2f}) -> {status}"
        )

    model_passed = all(
        result["passed"] for result in checks.values()
    )

    status = "PASS" if model_passed else "FAIL"

    validation_report["models"][registered_name] = {
        "metrics": metrics,
        "checks": checks,
        "quality_gate_status": status
    }

    print(f"\nFINAL MODEL STATUS: {status}")

    if not model_passed:
        validation_report["quality_gate_status"] = "FAIL"

# Save quality-gate report
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

with open(OUTPUT_PATH, "w") as file:
    json.dump(validation_report, file, indent=4)

print("\nQuality Gate Report saved:")
print(OUTPUT_PATH)

print("\nOverall CI Quality Gate:",
      validation_report["quality_gate_status"])

if validation_report["quality_gate_status"] == "FAIL":
    sys.exit(1)

print("\nGitHub Actions Quality Gate Completed Successfully!")
