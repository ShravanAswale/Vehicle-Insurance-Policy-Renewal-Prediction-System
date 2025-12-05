# model_train.py – train vehicle insurance renewal prediction model

import os
import pandas as pd
import numpy as np
import joblib

# different ML models tested during experiments
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE


# load cleaned + encoded dataset
data_path = "features/preprocessed.csv"
if not os.path.exists(data_path):
    raise FileNotFoundError("preprocessed.csv not found inside features/ folder")

df = pd.read_csv(data_path)
print("Data loaded:", df.shape)

# split features and target
X = df.drop("Response", axis=1)
y = df["Response"]

# train / test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# handle imbalance with SMOTE
print("Applying SMOTE...")
sm = SMOTE(random_state=42)
X_train_res, y_train_res = sm.fit_resample(X_train, y_train)
print("Balanced classes:", np.bincount(y_train_res))

# scale numerical features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_res)
X_test_scaled = scaler.transform(X_test)

# final chosen model (after testing Logistic Regression, RandomForest, SVM, etc.)
model = XGBClassifier(
    n_estimators=200,
    learning_rate=0.1,
    max_depth=6,
    objective="binary:logistic",
    eval_metric="logloss",
    random_state=42
)

# train model
print("Training XGBoost model...")
model.fit(X_train_scaled, y_train_res)

# evaluate
preds = model.predict(X_test_scaled)
acc = accuracy_score(y_test, preds)

print("\nAccuracy:", round(acc * 100, 2), "%")
print("\nClassification Report:\n", classification_report(y_test, preds))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, preds))

# save model + scaler
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/renewal_model_v3_xgb.pkl")
joblib.dump(scaler, "models/scaler_v3.pkl")

print("Model and scaler saved successfully.")
print("Training complete.")
