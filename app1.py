import os
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier

# Create models directory if it doesn't exist
os.makedirs("models", exist_ok=True)

# Load dataset
df = pd.read_csv("crop_nutrient_data.csv")

# Encode Crop labels
le = LabelEncoder()
df["Crop"] = le.fit_transform(df["Crop"])
joblib.dump(le, "models/label_encoder.pkl")  # Save encoder in models folder

# Prepare data
X = df.drop(columns=["Crop"])
y = df["Crop"]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
joblib.dump(scaler, "models/scaler.pkl")  # Save scaler in models folder

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Train model
model = XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', random_state=42)
model.fit(X_train, y_train)

# Save model
joblib.dump(model, "models/crop_model.pkl")  # Save model in models folder

print("✅ Model retrained and saved in 'models/' folder!")
