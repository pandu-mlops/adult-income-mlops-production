
import os
import json
import joblib
import mlflow
import mlflow.sklearn


def register_models():

    print("Starting MLflow Model Registry...")

    # 1. Configure MLflow
    mlflow.set_tracking_uri("sqlite:///mlflow.db")

    mlflow.set_experiment("Adult-Income-Classification")

    # 2. Load evaluation results
    with open("reports/model_comparison.json", "r") as file:
        evaluation_results = json.load(file)

    # 3. Define model files and registry names
    models = {
        "LogisticRegression": {
            "file": "models/LogisticRegression.joblib",
            "registered_name": "AdultIncomeLogisticRegression"
        },

        "RandomForest": {
            "file": "models/RandomForest.joblib",
            "registered_name": "AdultIncomeRandomForest"
        }
    }

    # 4. Register each model
    for model_name, details in models.items():

        print("\nRegistering:", model_name)

        model_path = details["file"]
        registered_name = details["registered_name"]

        if not os.path.exists(model_path):
            raise FileNotFoundError(model_path)

        # Load existing trained model
        model = joblib.load(model_path)

        # Get test evaluation metrics
        metrics = evaluation_results["models"][model_name]["metrics"]

        with mlflow.start_run(
            run_name=model_name + "-registration"
        ):

            # Log test metrics
            mlflow.log_metrics({
                "test_" + key: value
                for key, value in metrics.items()
            })

            # Log model in MLflow scikit-learn format
            model_info = mlflow.sklearn.log_model(
                sk_model=model,
                name="model",
                registered_model_name=registered_name
            )

            print("Registered model:", registered_name)
            print("Model URI:", model_info.model_uri)
            print("Test metrics:", metrics)

    print("\nBoth models registered successfully!")


if __name__ == "__main__":

    register_models()
