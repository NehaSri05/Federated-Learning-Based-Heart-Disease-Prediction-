import pandas as pd
import os

print("🚀 Combining UCI Heart Disease Datasets...")

# -------------------------
# STEP 1: Define column names
# -------------------------
columns = [
    "age", "sex", "cp", "trestbps", "chol", "fbs",
    "restecg", "thalach", "exang", "oldpeak",
    "slope", "ca", "thal", "target"
]

# -------------------------
# STEP 2: File paths
# -------------------------
base_path = "dataset"

files = [
    "processed.cleveland.data",
    "processed.hungarian.data",
    "processed.va.data"
]

dataframes = []

# -------------------------
# STEP 3: Load datasets
# -------------------------
for file in files:
    file_path = os.path.join(base_path, file)

    if not os.path.exists(file_path):
        print(f"❌ File not found: {file_path}")
        continue

    print(f"📂 Loading {file}...")

    df = pd.read_csv(file_path, names=columns)

    dataframes.append(df)

# -------------------------
# STEP 4: Combine datasets
# -------------------------
df = pd.concat(dataframes, ignore_index=True)

print(f"\n📊 Combined raw shape: {df.shape}")

# -------------------------
# STEP 5: Handle missing values
# -------------------------
df.replace("?", pd.NA, inplace=True)

# Convert all columns to numeric
df = df.apply(pd.to_numeric, errors='coerce')

# ✅ UPDATED: Fill missing instead of dropping
df.fillna(df.median(numeric_only=True), inplace=True)

print(f"📊 After cleaning: {df.shape}")

# -------------------------
# STEP 6: Fix target column
# -------------------------
# Original UCI target:
# 0 = no disease
# 1,2,3,4 = disease

df["target"] = df["target"].apply(lambda x: 1 if x > 0 else 0)

# -------------------------
# STEP 7: Save dataset
# -------------------------
output_path = os.path.join(base_path, "combined.csv")
df.to_csv(output_path, index=False)

print("\n✅ Combined dataset saved at:", output_path)
print("🎯 Final dataset ready for training!")