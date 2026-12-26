
import os
import json
import argparse

import pandas as pd
from sklearn.model_selection import train_test_split


def preprocess_data(input_path, output_dir):

    print("Starting Adult Income preprocessing...")

    # 1. Load dataset
    df = pd.read_csv(input_path)

    print("Original dataset shape:", df.shape)

    # 2. Validate required columns
    target_column = "income_above_50k"

    if target_column not in df.columns:
        raise ValueError("Target column is missing!")

    # 3. Check missing values
    missing_values = int(df.isnull().sum().sum())
    print("Missing values:", missing_values)

    if missing_values > 0:
        raise ValueError("Dataset contains missing values. Review before training.")

    # 4. Check duplicate records
    duplicates = int(df.duplicated().sum())
    print("Duplicate records found:", duplicates)

    df = df.drop_duplicates().copy()

    print("Shape after removing duplicates:", df.shape)

    # 5. Validate target values
    if not set(df[target_column].unique()).issubset({0, 1}):
        raise ValueError("Target must contain only 0 and 1.")

    # 6. Separate features and target
    X = df.drop(columns=[target_column])
    y = df[target_column]

    # 7. Stratified train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # 8. Recombine features and target
    train_df = X_train.copy()
    train_df[target_column] = y_train

    test_df = X_test.copy()
    test_df[target_column] = y_test

    # 9. Create output folders
    train_dir = os.path.join(output_dir, "train")
    test_dir = os.path.join(output_dir, "test")

    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)

    # 10. Save datasets
    train_df.to_csv(
        os.path.join(train_dir, "train.csv"),
        index=False
    )

    test_df.to_csv(
        os.path.join(test_dir, "test.csv"),
        index=False
    )

    # 11. Save preprocessing metadata
    metadata = {
        "original_rows": int(len(pd.read_csv(input_path))),
        "duplicate_rows_removed": duplicates,
        "final_rows": int(len(df)),
        "training_rows": int(len(train_df)),
        "testing_rows": int(len(test_df)),
        "missing_values": missing_values,
        "target_column": target_column,
        "target_distribution": {
            str(k): int(v)
            for k, v in df[target_column].value_counts().items()
        }
    }

    with open(
        os.path.join(output_dir, "preprocessing_metadata.json"),
        "w"
    ) as file:
        json.dump(metadata, file, indent=4)

    print("\nPreprocessing completed successfully!")
    print("Training shape:", train_df.shape)
    print("Testing shape:", test_df.shape)
    print("Metadata saved.")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        default="data/adult_final.csv"
    )

    parser.add_argument(
        "--output",
        default="data/processed"
    )

    args = parser.parse_args()

    preprocess_data(args.input, args.output)
