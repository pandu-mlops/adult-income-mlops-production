
import os
import json
import mlflow


def track_experiments():

    print("Starting MLflow experiment tracking...")

    # 1. Configure MLflow
    mlflow.set_tracking_uri("sqlite:///mlflow.db")

    mlflow.set_experiment("Adult-Income-Classification")

    # 2. Load existing training metrics
    with open("models/training_metrics.json", "r") as file:
        training_results = json.load(file)

    # 3. Load existing evaluation results
    with open("reports/model_comparison.json", "r") as file:
        evaluation_results = json.load(file)

    # 4. Define model artifact files
    model_files = {
        "LogisticRegression": "models/LogisticRegression.joblib",
        "RandomForest": "models/RandomForest.joblib"
    }

    # 5. Define model parameters
    model_parameters = {
        "LogisticRegression": {
            "model_type": "LogisticRegression",
            "scaling": "StandardScaler",
            "max_iter": 1000,
            "random_state": 42
        },
        "RandomForest": {
            "model_type": "RandomForest",
            "n_estimators": 100,
            "max_depth": 10,
            "random_state": 42
        }
    }

    # 6. Create one MLflow run for each model
    for model_name, model_path in model_files.items():

        print("\nTracking:", model_name)

        if not os.path.exists(model_path):
            raise FileNotFoundError(model_path)

        train_metrics = training_results[model_name]

        test_metrics = evaluation_results["models"][model_name]["metrics"]

        with mlflow.start_run(run_name=model_name):

            # Log model parameters
            mlflow.log_params(model_parameters[model_name])

            # Log training metrics
            for metric_name, value in train_metrics.items():
                mlflow.log_metric(
                    "train_" + metric_name,
                    value
                )

            # Log test evaluation metrics
            for metric_name, value in test_metrics.items():
                mlflow.log_metric(
                    "test_" + metric_name,
                    value
                )

            # Log test dataset size
            mlflow.log_param(
                "test_records",
                evaluation_results["test_records"]
            )

            # Log model artifact
            mlflow.log_artifact(
                model_path,
                artifact_path="model_artifacts"
            )

            # Log training and evaluation reports
            mlflow.log_artifact(
                "models/training_metrics.json",
                artifact_path="reports"
            )

            mlflow.log_artifact(
                "reports/model_comparison.json",
                artifact_path="reports"
            )

            print("Training metrics logged:", train_metrics)
            print("Test metrics logged:", test_metrics)
            print("Model artifact logged successfully.")
            print("MLflow Run ID:", mlflow.active_run().info.run_id)

    print("\nAll MLflow experiments tracked successfully!")


if __name__ == "__main__":

    track_experiments()
