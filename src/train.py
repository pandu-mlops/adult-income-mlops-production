
import os
import json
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


def train_models(train_path, model_dir):

    print("Starting model training...")

    # 1. Load training dataset
    df = pd.read_csv(train_path)

    target = "income_above_50k"

    X_train = df.drop(columns=[target])
    y_train = df[target]

    print("Training records:", len(X_train))

    # 2. Define models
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

    results = {}

    # 3. Create model directory
    os.makedirs(model_dir, exist_ok=True)

    # 4. Train and save both models
    for name, model in models.items():

        print(f"\nTraining {name}...")

        model.fit(X_train, y_train)

        predictions = model.predict(X_train)

        metrics = {
            "accuracy": float(
                accuracy_score(y_train, predictions)
            ),
            "precision": float(
                precision_score(y_train, predictions, zero_division=0)
            ),
            "recall": float(
                recall_score(y_train, predictions, zero_division=0)
            ),
            "f1_score": float(
                f1_score(y_train, predictions, zero_division=0)
            )
        }

        results[name] = metrics

        # Save each model separately
        model_path = os.path.join(
            model_dir,
            name + ".joblib"
        )

        joblib.dump(model, model_path)

        print("Training metrics:", metrics)
        print("Model saved:", model_path)

    # 5. Save training metrics
    metrics_path = os.path.join(
        model_dir,
        "training_metrics.json"
    )

    with open(metrics_path, "w") as file:
        json.dump(results, file, indent=4)

    print("\nTraining metrics saved:", metrics_path)
    print("\nBoth models trained and saved successfully!")


if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--train",
        default="data/processed/train/train.csv"
    )

    parser.add_argument(
        "--model-dir",
        default="models"
    )

    args = parser.parse_args()

    train_models(args.train, args.model_dir)
