import sys
import os
import pandas as pd

# Add src to path so we can import modules
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from data_loader import load_data
from utils import add_quality_label
from eda import perform_eda
from model_training import split_data, train_and_evaluate_models, tune_svm

def main():
    print("--------------------------------------------------")
    print("Starting Wine Quality Prediction Pipeline")
    print("--------------------------------------------------")

    # 1. Load Data
    print("\n[Step 1] Loading Data...")
    try:
        # Assuming run from wine-quality-prediction directory or root
        # Adjust path if necessary. Using relative path from this script.
        base_dir = os.path.dirname(__file__)
        data_path = os.path.join(base_dir, 'data', 'winequality.csv')
        df = load_data(data_path)
        print("Data loaded successfully.")
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    # 2. Add Label
    print("\n[Step 2] Adding Quality Label...")
    df = add_quality_label(df)
    print("Quality label added.")

    # 3. EDA
    print("\n[Step 3] Performing EDA...")
    perform_eda(df)

    # 4. Split Data
    print("\n[Step 4] Splitting Data...")
    X = df.drop(['quality', 'quality_label'], axis=1)
    y = df['quality_label']
    X_train, X_test, y_train, y_test = split_data(X, y)
    print(f"Train set: {X_train.shape}, Test set: {X_test.shape}")

    # 5. Train Models
    print("\n[Step 5] Training and Evaluating Models...")
    results = train_and_evaluate_models(X_train, y_train, X_test, y_test)
    print("\nModel Results:")
    for name, score in results.items():
        print(f"{name}: {score:.4f}")

    # 6. Hyperparameter Tuning
    print("\n[Step 6] Tuning SVM...")
    best_params, best_score = tune_svm(X_train, y_train)
    print(f"Best SVM Params: {best_params}")
    print(f"Best CV Score: {best_score:.4f}")

    print("\n--------------------------------------------------")
    print("Pipeline Complete")
    print("--------------------------------------------------")

if __name__ == "__main__":
    main()
