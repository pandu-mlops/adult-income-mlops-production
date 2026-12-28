
import os
import json
import argparse
import joblib
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


def resolve_csv_path(path):

    """Resolve a CSV file from a local path or SageMaker channel directory."""

    if os.path.isfile(path):
        return path

    if os.path.isdir(path):

        csv_files = [
            f for f in os.listdir(path)
            if f.lower().endswith(".csv")
        ]

        if len(csv_files) != 1:
            raise ValueError(
                f"Expected exactly one CSV file in {path}, "
                f"but found: {csv_files}"
            )

        return os.path.join(path, csv_files[0])

    raise FileNotFoundError(
        f"Dataset path not found: {path}"
    )


def train_and_evaluate(train_path, test_path, model_dir):

    print("Starting SageMaker Adult Income training...")

    # 1. Resolve dataset paths
    train_path = resolve_csv_path(train_path)
    test_path = resolve_csv_path(test_path)

    print("Training dataset:", train_path)
    print("Testing dataset:", test_path)

    # 2. Load training and testing datasets
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    target = "income_above_50k"

    if target not in train_df.columns:
        raise ValueError(f"Target column missing: {target}")

    if target not in test_df.columns:
        raise ValueError(f"Target column missing: {target}")

    if list(train_df.columns) != list(test_df.columns):
        raise ValueError(
            "Training and testing columns do not match."
        )

    X_train = train_df.drop(columns=[target])
    y_train = train_df[target]

    X_test = test_df.drop(columns=[target])
    y_test = test_df[target]

    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))
    print("Features:", list(X_train.columns))

    # 3. Define both ML models
    models = {

        "LogisticRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                max_iter=1000,
                random_state=42
            ))
        ]),

        "RandomForest": RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=42
        )
    }

    # 4. Create model output directory
    os.makedirs(model_dir, exist_ok=True)

    results = {}

    # 5. Train and evaluate both models
    for name, model in models.items():

        print(f"\nTraining {name}...")

        model.fit(X_train, y_train)

        # Evaluate using separate test dataset
        predictions = model.predict(X_test)

        metrics = {
            "accuracy": float(
                accuracy_score(y_test, predictions)
            ),

            "precision": float(
                precision_score(
                    y_test,
                    predictions,
                    zero_division=0
                )
            ),

            "recall": float(
                recall_score(
                    y_test,
                    predictions,
                    zero_division=0
                )
            ),

            "f1_score": float(
                f1_score(
                    y_test,
                    predictions,
                    zero_division=0
                )
            )
        }

        results[name] = metrics

        # Save trained model
        model_path = os.path.join(
            model_dir,
            name + ".joblib"
        )

        joblib.dump(model, model_path)

        print("Test metrics:", metrics)
        print("Model saved:", model_path)

    # 6. Save evaluation metrics
    metrics_path = os.path.join(
        model_dir,
        "test_metrics.json"
    )

    with open(metrics_path, "w") as file:
        json.dump(results, file, indent=4)

    print("\nTest metrics saved:", metrics_path)

    print("\nBoth SageMaker models trained and evaluated successfully!")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Adult Income SageMaker training"
    )

    parser.add_argument(
        "--train",
        default=os.environ.get("SM_CHANNEL_TRAIN")
    )

    parser.add_argument(
        "--test",
        default=os.environ.get("SM_CHANNEL_TEST")
    )

    parser.add_argument(
        "--model-dir",
        default=os.environ.get(
            "SM_MODEL_DIR",
            "models/sagemaker"
        )
    )

    args = parser.parse_args()

    if not args.train or not args.test:
        parser.error(
            "Training and testing dataset paths are required."
        )

    train_and_evaluate(
        args.train,
        args.test,
        args.model_dir
    )
