import pandas as pd
import joblib
import numpy as np
import shap
import matplotlib.pyplot as plt

# Load Artifacts
print("Loading artifacts...")
try:
    model = joblib.load("rf_adult_model.pkl")
    encoder = joblib.load("onehot_encoder.pkl")
    model_features = joblib.load("model_feature_columns.pkl")
except Exception as e:
    print(f"Error loading artifacts: {e}")
    exit(1)

# Create dummy processed data (1 sample)
# We need a DataFrame with the correct columns
processed_df = pd.DataFrame(np.zeros((1, len(model_features))), columns=model_features)

print("Calculating SHAP values...")
try:
    shap_explainer = shap.TreeExplainer(model)
    shap_values = shap_explainer.shap_values(processed_df)
    
    print(f"Type of shap_values: {type(shap_values)}")
    if isinstance(shap_values, list):
        print(f"Length of shap_values list: {len(shap_values)}")
        sv = shap_values[1][0]
    elif len(shap_values.shape) == 3:
        print(f"Shape of shap_values: {shap_values.shape}")
        sv = shap_values[0, :, 1] # Sample 0, All Features, Class 1
    else:
        print(f"Shape of shap_values: {shap_values.shape}")
        sv = shap_values[0]

    print(f"Expected value type: {type(shap_explainer.expected_value)}")
    print(f"Expected value: {shap_explainer.expected_value}")
    
    if isinstance(shap_explainer.expected_value, list) or isinstance(shap_explainer.expected_value, np.ndarray):
         ev = shap_explainer.expected_value[1]
    else:
         ev = shap_explainer.expected_value

    print(f"Calling force_plot with:")
    print(f"base_value: {ev}")
    print(f"shap_values (sv): shape {sv.shape}")
    print(f"features (processed_df.iloc[0]): shape {processed_df.iloc[0].shape}")

    # Attempt to reproduce error
    shap.force_plot(ev, sv, processed_df.iloc[0], matplotlib=True, show=False)
    print("Force plot created successfully.")

except Exception as e:
    print(f"Caught Error: {e}")
