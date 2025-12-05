# preprocess.py – clean and prepare Kaggle vehicle insurance data

import os
import pandas as pd

# load Kaggle training data
input_path = "scored/train.csv"
if not os.path.exists(input_path):
    raise FileNotFoundError("train.csv not found inside scored/ folder")

df = pd.read_csv(input_path)
print("Loaded:", df.shape)

# remove missing rows
df = df.dropna()
print("After dropping nulls:", df.shape)

# drop ID column if present
if "id" in df.columns:
    df = df.drop("id", axis=1)

# one-hot encode all categorical fields
df = pd.get_dummies(df)
print("After encoding:", df.shape)

# save processed file
os.makedirs("features", exist_ok=True)
output_path = "features/preprocessed.csv"
df.to_csv(output_path, index=False)

print("Saved →", output_path)
print("Preprocessing complete.")
