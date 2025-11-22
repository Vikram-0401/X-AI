import pickle
import joblib
import pandas as pd
import os

def load_pickle(filename):
    try:
        with open(filename, 'rb') as f:
            return pickle.load(f)
    except Exception as e_pickle:
        try:
            return joblib.load(filename)
        except Exception as e_joblib:
            return f"Pickle error: {e_pickle}, Joblib error: {e_joblib}"

files = [
    "model_feature_columns.pkl",
    "numeric_cols.pkl",
    "onehot_encoder.pkl",
    "sensitive_attr.pkl",
    # "rf_adult_model.pkl" # Skipping model for now to avoid huge output, just want metadata
]

for file in files:
    if os.path.exists(file):
        print(f"--- {file} ---")
        content = load_pickle(file)
        print(content)
        print(type(content))
        if hasattr(content, 'categories_'):
            print("Categories:")
            for i, cats in enumerate(content.categories_):
                print(f"Feature {i}: {cats}")
        if hasattr(content, 'feature_names_in_'):
            print("Feature names in:", content.feature_names_in_)
        print("\n")
