"""
Evaluation Pipeline - UPDATED FOR FEDAVG

✔ MLP → Federated (global model)
✔ RF + XGB → Centralized
✔ Logic unchanged
"""

import os
import sys
import torch
import numpy as np
import pickle
from typing import Dict

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from client.model import HeartDiseaseMLP
from client.data_preprocessing import DataPreprocessor

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix


class LocalEvaluator:

    def __init__(self, client_id: int, device: str = "cpu"):
        self.client_id = client_id
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

    # -------------------------
    # LOAD MLP MODEL
    # -------------------------
    def load_model(self, model_path: str, num_features: int) -> HeartDiseaseMLP:

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"[Client {self.client_id}] Model not found: {model_path}")

        print(f"[Client {self.client_id}] Loading model from: {model_path}")

        model = HeartDiseaseMLP(input_size=num_features)
        model.load_state_dict(torch.load(model_path, map_location=self.device))
        model.to(self.device)
        model.eval()

        print(f"[Client {self.client_id}] ✓ Model loaded successfully")

        return model

    # -------------------------
    # EVALUATE MLP
    # -------------------------
    def evaluate_model(self, model, X_test, y_test) -> Dict:

        print(f"\n[Client {self.client_id}] Evaluating MLP model...")

        X_test_tensor = torch.FloatTensor(X_test).to(self.device)

        with torch.no_grad():
            outputs = model(X_test_tensor)
            probabilities = outputs.cpu().numpy()

        predictions = np.argmax(probabilities, axis=1)
        y_test_flat = y_test.flatten()

        accuracy = accuracy_score(y_test_flat, predictions)
        precision = precision_score(y_test_flat, predictions, average='weighted', zero_division=0)
        recall = recall_score(y_test_flat, predictions, average='weighted', zero_division=0)
        f1 = f1_score(y_test_flat, predictions, average='weighted', zero_division=0)

        cm = confusion_matrix(y_test_flat, predictions)

        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'confusion_matrix': cm
        }

    # -------------------------
    # EVALUATE SKLEARN MODELS
    # -------------------------
    def evaluate_sklearn_model(self, model, X_test, y_test):

        predictions = model.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(y_test, predictions, average='weighted', zero_division=0)
        recall = recall_score(y_test, predictions, average='weighted', zero_division=0)
        f1 = f1_score(y_test, predictions, average='weighted', zero_division=0)

        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1
        }

    # -------------------------
    # PRINT RESULTS
    # -------------------------
    def print_results(self, metrics: Dict):

        print(f"\n[Client {self.client_id}] " + "=" * 60)
        print(f"[Client {self.client_id}] MLP (Federated) RESULTS")
        print(f"[Client {self.client_id}] " + "=" * 60)

        print(f"\nAccuracy:  {metrics['accuracy']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall:    {metrics['recall']:.4f}")
        print(f"F1-Score:  {metrics['f1_score']:.4f}")

        print("\nConfusion Matrix:")
        print(metrics['confusion_matrix'])


# ==========================================================
# MAIN
# ==========================================================
def evaluate_model():

    client_id = 1

    print(f"\n[Client {client_id}] STARTING EVALUATION")

    dataset_path = "dataset/combined.csv"

    preprocessor = DataPreprocessor(client_id=client_id)

    data = preprocessor.preprocess(
        file_path=dataset_path,
        test_size=0.2,
        random_state=42,
        normalize=True
    )

    evaluator = LocalEvaluator(client_id)

    # 🔥 LOAD FEDERATED MODEL
    mlp_model = evaluator.load_model(
        model_path="models/global_mlp.pth",
        num_features=data['num_features']
    )

    mlp_metrics = evaluator.evaluate_model(
        mlp_model,
        data['X_test'],
        data['y_test']
    )

    evaluator.print_results(mlp_metrics)

    # -------------------------
    # LOAD RF & XGB
    # -------------------------
    rf_model = None
    xgb_model = None

    if os.path.exists("models/rf.pkl"):
        with open("models/rf.pkl", "rb") as f:
            rf_model = pickle.load(f)
        print("\n✓ Random Forest loaded")

    if os.path.exists("models/xgb.pkl"):
        with open("models/xgb.pkl", "rb") as f:
            xgb_model = pickle.load(f)
        print("✓ XGBoost loaded")

    # -------------------------
    # MODEL COMPARISON
    # -------------------------
    print("\n" + "=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)

    print("\nModel        | Accuracy | Precision | Recall | F1-score")
    print("------------------------------------------------------")

    print(f"MLP (FL)     | {mlp_metrics['accuracy']:.4f} | {mlp_metrics['precision']:.4f} | {mlp_metrics['recall']:.4f} | {mlp_metrics['f1_score']:.4f}")

    if rf_model:
        rf_metrics = evaluator.evaluate_sklearn_model(rf_model, data['X_test'], data['y_test'])
        print(f"RandomForest | {rf_metrics['accuracy']:.4f} | {rf_metrics['precision']:.4f} | {rf_metrics['recall']:.4f} | {rf_metrics['f1_score']:.4f}")

    if xgb_model:
        xgb_metrics = evaluator.evaluate_sklearn_model(xgb_model, data['X_test'], data['y_test'])
        print(f"XGBoost      | {xgb_metrics['accuracy']:.4f} | {xgb_metrics['precision']:.4f} | {xgb_metrics['recall']:.4f} | {xgb_metrics['f1_score']:.4f}")

    return mlp_metrics


if __name__ == "__main__":
    evaluate_model()