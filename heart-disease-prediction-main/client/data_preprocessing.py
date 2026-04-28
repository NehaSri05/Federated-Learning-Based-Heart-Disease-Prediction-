"""
Data Preprocessing Module
FINAL VERSION: Balanced 3-Class (LOW / MEDIUM / HIGH)
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import os
import pickle


class DataPreprocessor:

    def __init__(self, client_id: int = 0):
        self.client_id = client_id
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.target_column = None
        self.feature_columns = None
        self.num_features = None

        print(f"[Client {self.client_id}] Preprocessor initialized")

    def load_data(self, file_path: str) -> pd.DataFrame:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Dataset not found: {file_path}")

        df = pd.read_csv(file_path)
        print(f"[Client {self.client_id}] Loaded {df.shape[0]} samples")
        return df

    def identify_target_column(self, df: pd.DataFrame) -> str:
        possible_targets = ['target', 'HeartDisease', 'heart_disease']

        for col in possible_targets:
            if col in df.columns:
                self.target_column = col
                return col

        self.target_column = df.columns[-1]
        return self.target_column

    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        for col in df.columns:
            if df[col].isnull().sum() > 0:
                if df[col].dtype == 'object':
                    df[col].fillna(df[col].mode()[0], inplace=True)
                else:
                    df[col].fillna(df[col].median(), inplace=True)

        return df

    def encode_categorical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        for col in df.select_dtypes(include=['object']).columns:
            if col != self.target_column:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col])
                self.label_encoders[col] = le

        return df

    def separate_features_and_target(self, df: pd.DataFrame):

        if self.target_column is None:
            self.identify_target_column(df)

        X = df.drop(columns=[self.target_column])

        # -------------------------
        # Risk-based label creation
        # -------------------------
        risk_score = (
            (X['chol'] / 300) * 2.0 +
            (X['trestbps'] / 200) * 1.8 +
            ((200 - X['thalach']) / 200) * 2.0 +
            (X['oldpeak'] / 5) * 2.5 +
            (X['ca'] / 4) * 2.0 +
            (X['cp'] / 4) * 1.2 +
            (X['exang']) * 1.5
        )

        risk_score = risk_score.values

        low_threshold = np.percentile(risk_score, 33)
        high_threshold = np.percentile(risk_score, 66)

        y = []

        for score in risk_score:
            if score <= low_threshold:
                y.append(0)
            elif score <= high_threshold:
                y.append(1)
            else:
                y.append(2)

        y = np.array(y)

        print(f"\n[Client {self.client_id}] CLASS DISTRIBUTION:")
        unique, counts = np.unique(y, return_counts=True)
        print(dict(zip(unique, counts)))

        self.feature_columns = X.columns.tolist()
        self.num_features = X.shape[1]

        return X, y

    # -------------------------
    # FEATURE SELECTION REMOVED
    # -------------------------
    def apply_feature_selection(self, X, y, k=13):

        print(f"\n[Client {self.client_id}] FEATURE SELECTION SKIPPED")

        X_selected = X  # Use all features

        self.num_features = X_selected.shape[1]

        print("\nUsing all features:")
        print(self.feature_columns)

        return X_selected

    def normalize_features(self, X_train, X_test=None):
        X_train = self.scaler.fit_transform(X_train)

        if X_test is not None:
            X_test = self.scaler.transform(X_test)

        return X_train, X_test

    def preprocess(self, file_path: str, test_size: float = 0.2, random_state: int = 42, normalize: bool = True):

        print("\n" + "=" * 50)
        print(f"[Client {self.client_id}] STARTING PREPROCESSING")
        print("=" * 50)

        df = self.load_data(file_path)
        self.identify_target_column(df)
        df = self.handle_missing_values(df)
        df = self.encode_categorical_features(df)

        X, y = self.separate_features_and_target(df)

        # 🔥 Now just passes all features
        X = self.apply_feature_selection(X, y)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=test_size,
            random_state=random_state,
            stratify=y
        )

        # ❌ SMOTE REMOVED (hurting performance)

        if normalize:
            X_train, X_test = self.normalize_features(X_train, X_test)

        print("\n[Client] Final Shapes:")
        print("X_train:", X_train.shape)
        print("X_test :", X_test.shape)

        return {
            'X_train': X_train,
            'X_test': X_test,
            'y_train': y_train,
            'y_test': y_test,
            'num_features': self.num_features
        }