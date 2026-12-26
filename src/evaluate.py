
import os
import json
import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


def evaluate_models(test_path, model_dir, output_dir):

    print("Starting evaluation of both models...")

    # 1. Load independent test dataset
    test_df = pd.read_csv(test_path)

    target = "income_above_50k"

    X_test = test_df.drop(columns=[target])
    y_test = test_df[target]

    print("Testing records:", len(X_test))

    # 2. Define model artifact paths
    model_files = {
        "LogisticRegression": "LogisticRegression.joblib",
        "RandomForest": "RandomForest.joblib"
    }

    all_results = {}

    # 3. Evaluate each model
    for name, filename in model_files.items():

        print("\n" + "=" * 50)
        print("Evaluating:", name)
        print("=" * 50)

        model_path = os.path.join(model_dir, filename)

        model = joblib.load(model_path)

        print("Loaded model:", model_path)

        predictions = model.predict(X_test)

        # 4. Calculate evaluation metrics
        metrics = {
            "accuracy": float(
                accuracy_score(y_test, predictions)
            ),
            "precision": float(
                precision_score(y_test, predictions, zero_division=0)
            ),
            "recall": float(
                recall_score(y_test, predictions, zero_division=0)
            ),
            "f1_score": float(
                f1_score(y_test, predictions, zero_division=0)
            )
        }

        # 5. Generate confusion matrix
        cm = confusion_matrix(
            y_test,
            predictions,
            labels=[0, 1]
        )

        # 6. Generate classification report
        report = classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["Income <= 50K", "Income > 50K"],
            output_dict=True,
            zero_division=0
        )

        all_results[name] = {
            "metrics": metrics,
            "confusion_matrix": cm.tolist(),
            "classification_report": report
        }

        # 7. Display results
        print("\nEvaluation metrics:")

        for metric, value in metrics.items():
            print(f"{metric}: {value:.4f} ({value * 100:.2f}%)")

        print("\nConfusion matrix:")
        print(cm)

        print("\nClassification report:")
        print(classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["Income <= 50K", "Income > 50K"],
            zero_division=0
        ))

    # 8. Display model comparison
    print("\nMODEL COMPARISON")
    print("-" * 65)
    print(f"{'Model':<22}{'Accuracy':<14}{'Precision':<14}{'Recall':<12}{'F1-score'}")

    for name, result in all_results.items():

        metrics = result["metrics"]

        print(
            f"{name:<22}"
            f"{metrics['accuracy']:<14.4f}"
            f"{metrics['precision']:<14.4f}"
            f"{metrics['recall']:<12.4f}"
            f"{metrics['f1_score']:.4f}"
        )

    # 9. Save comparison results
    os.makedirs(output_dir, exist_ok=True)

    output_path = os.path.join(
        output_dir,
        "model_comparison.json"
    )

    with open(output_path, "w") as file:
        json.dump({
            "test_records": int(len(X_test)),
            "models": all_results
        }, file, indent=4)

    print("\nComparison results saved:", output_path)
    print("\nBoth models evaluated successfully!")


if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--test",
        default="data/processed/test/test.csv"
    )

    parser.add_argument(
        "--model-dir",
        default="models"
    )

    parser.add_argument(
        "--output-dir",
        default="reports"
    )

    args = parser.parse_args()

    evaluate_models(
        args.test,
        args.model_dir,
        args.output_dir
    )
