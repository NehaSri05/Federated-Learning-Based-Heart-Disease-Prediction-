"""
Heart Disease MLP Model
FINAL VERSION: 3-Class Classification (LOW / MEDIUM / HIGH)

✔ Output = 3 neurons
✔ No sigmoid in forward
✔ Works with CrossEntropyLoss
✔ Softmax used only during prediction
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

# 🔥 NEW IMPORTS (for comparison models)
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


class HeartDiseaseMLP(nn.Module):
    """
    Multilayer Perceptron for 3-Class Heart Disease Risk Prediction

    Classes:
        0 → LOW RISK
        1 → MEDIUM RISK
        2 → HIGH RISK
    """

    def __init__(self, input_size: int):
        super(HeartDiseaseMLP, self).__init__()

        # -------------------------
        # 🔥 IMPROVED ARCHITECTURE (NO LOGIC CHANGE)
        # -------------------------
        self.hidden1 = nn.Linear(input_size, 128)
        self.hidden2 = nn.Linear(128, 64)
        self.hidden3 = nn.Linear(64, 32)

        # ✅ FIXED: Reduced dropout (better for small dataset)
        self.dropout = nn.Dropout(0.2)

        # 🔥 IMPORTANT: 3 OUTPUT NEURONS
        self.output = nn.Linear(32, 3)

        # Initialize weights
        self._initialize_weights()

    def _initialize_weights(self):
        """
        Xavier Initialization for stable training
        """
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward Pass

        IMPORTANT:
        - No sigmoid here
        - No softmax here
        - Output = RAW LOGITS (required for CrossEntropyLoss)
        """

        x = F.relu(self.hidden1(x))
        x = self.dropout(x)

        x = F.relu(self.hidden2(x))
        x = self.dropout(x)

        x = F.relu(self.hidden3(x))

        # 🔥 RAW LOGITS (shape: [batch_size, 3])
        x = self.output(x)

        return x

    # -------------------------
    # Prediction Utilities
    # -------------------------
    def predict(self, x: torch.Tensor):
        """
        Returns predicted class (0, 1, 2)
        """
        logits = self.forward(x)
        preds = torch.argmax(logits, dim=1)
        return preds

    def predict_proba(self, x: torch.Tensor):
        """
        Returns class probabilities
        """
        logits = self.forward(x)
        probs = torch.softmax(logits, dim=1)
        return probs


# -------------------------
# Factory Function (MLP)
# -------------------------
def create_model(input_size: int) -> HeartDiseaseMLP:
    return HeartDiseaseMLP(input_size)


# ==========================================================
# 🔥 COMPARISON MODELS (UNCHANGED)
# ==========================================================

def get_random_forest():
    """
    Random Forest Model for Comparison (Centralized)
    """
    return RandomForestClassifier(
        n_estimators=100,
        max_depth=5,
        random_state=42
    )


def get_xgboost():
    """
    XGBoost Model for Comparison (Centralized)
    """
    return XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.1,
        use_label_encoder=False,
        eval_metric='mlogloss'
    )


# ==========================================================
# TEST RUN
# ==========================================================
if __name__ == "__main__":
    print("=" * 60)
    print("3-CLASS HEART DISEASE MODEL TEST")
    print("=" * 60)

    input_features = 13
    model = create_model(input_features)

    print(f"\nModel Created with Input Size: {input_features}")

    dummy = torch.randn(5, input_features)

    logits = model(dummy)
    probs = model.predict_proba(dummy)
    preds = model.predict(dummy)

    print("\nLogits:\n", logits)
    print("\nProbabilities:\n", probs)
    print("\nPredicted Classes:\n", preds)

    # 🔥 Test comparison models
    rf = get_random_forest()
    xgb = get_xgboost()

    print("\n✓ Random Forest and XGBoost models initialized")
    print("\n✓ Model ready for training with CrossEntropyLoss")