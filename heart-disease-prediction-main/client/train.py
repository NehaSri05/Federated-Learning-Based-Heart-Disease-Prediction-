"""
Federated + Centralized Hybrid Training Pipeline

✔ MLP → Federated (FedAvg - MULTI ROUND)
✔ RF + XGB → Centralized
✔ Logic preserved
✔ FIXED: Proper training (batch learning)
"""

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
import pickle

from torch.utils.data import TensorDataset, DataLoader
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from client.model import HeartDiseaseMLP
from client.data_preprocessing import DataPreprocessor


# ==========================================================
# 🔥 LOCAL TRAIN FUNCTION (CLIENT SIDE)
# ==========================================================
def train_local_model(X, y, num_features, device, global_weights, lr=0.0005, epochs=150):

    model = HeartDiseaseMLP(num_features)

    model.load_state_dict(global_weights)
    model.to(device)

    X_tensor = torch.FloatTensor(X)
    y_tensor = torch.LongTensor(y)

    dataset = TensorDataset(X_tensor, y_tensor)
    loader = DataLoader(dataset, batch_size=32, shuffle=True)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        for batch_X, batch_y in loader:

            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()

    return model.state_dict()


# ==========================================================
# 🔥 FEDAVG FUNCTION
# ==========================================================
def fedavg(weights_list):
    avg_weights = {}

    for key in weights_list[0].keys():
        avg_weights[key] = sum([w[key] for w in weights_list]) / len(weights_list)

    return avg_weights


# ==========================================================
# MAIN
# ==========================================================
if __name__ == "__main__":

    print("🔥 STARTING HYBRID TRAINING PIPELINE")

    client_id = 1
    dataset_path = "dataset/combined.csv"

    if not os.path.exists(dataset_path):
        print("❌ Dataset not found:", dataset_path)
        exit()

    # -------------------------
    # PREPROCESSING
    # -------------------------
    print("\n📊 Step 1: Preprocessing...")

    preprocessor = DataPreprocessor(client_id=client_id)

    data = preprocessor.preprocess(
        file_path=dataset_path,
        test_size=0.2,
        random_state=42,
        normalize=True
    )

    os.makedirs("models", exist_ok=True)

    with open("models/scaler.pkl", "wb") as f:
        pickle.dump(preprocessor.scaler, f)

    print("✅ Scaler saved")

    X_train = data['X_train']
    y_train = data['y_train']
    X_test = data['X_test']
    y_test = data['y_test']
    num_features = data['num_features']

    import numpy as np

    print("Class distribution:", np.unique(y_train, return_counts=True))

    # 🔥 IMPORTANT DEBUG (YOU ASKED THIS)
    print("Sample y values:", y_train[:20])

    # ==========================================================
    # 🔥 FEDERATED TRAINING (MLP)
    # ==========================================================
    print("\n🚀 Step 2: Federated Training (MLP)...")

    X_c1, X_temp, y_c1, y_temp = train_test_split(X_train, y_train, test_size=0.66, random_state=42)
    X_c2, X_c3, y_c2, y_c3 = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

    device = torch.device("cpu")

    global_model = HeartDiseaseMLP(num_features)
    global_weights = global_model.state_dict()

    rounds = 5

    for r in range(rounds):
        print(f"\n🔁 Federated Round {r+1}")

        print("🔹 Training Client 1...")
        w1 = train_local_model(X_c1, y_c1, num_features, device, global_weights)

        print("🔹 Training Client 2...")
        w2 = train_local_model(X_c2, y_c2, num_features, device, global_weights)

        print("🔹 Training Client 3...")
        w3 = train_local_model(X_c3, y_c3, num_features, device, global_weights)

        print("🧠 Applying FedAvg...")
        global_weights = fedavg([w1, w2, w3])

    global_model.load_state_dict(global_weights)

    print("✅ Federated MLP model ready")

    # ==========================================================
    # 🔥 CENTRALIZED MODELS
    # ==========================================================
    print("\n📊 Step 3: Training RF + XGB (Centralized)...")

    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)
    print("✅ Random Forest trained")

    xgb_model = XGBClassifier(
        n_estimators=100,
        learning_rate=0.1,
        use_label_encoder=False,
        eval_metric='mlogloss'
    )
    xgb_model.fit(X_train, y_train)
    print("✅ XGBoost trained")

    # ==========================================================
    # SAVE MODELS
    # ==========================================================
    torch.save(global_model.state_dict(), "models/global_mlp.pth")

    with open("models/rf.pkl", "wb") as f:
        pickle.dump(rf_model, f)

    with open("models/xgb.pkl", "wb") as f:
        pickle.dump(xgb_model, f)

    print("\n💾 All models saved successfully")