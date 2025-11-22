import pandas as pd
import joblib
import numpy as np

# Load Artifacts
print("Loading artifacts...")
try:
    model = joblib.load("rf_adult_model.pkl")
    encoder = joblib.load("onehot_encoder.pkl")
    model_features = joblib.load("model_feature_columns.pkl")
    numeric_cols = joblib.load("numeric_cols.pkl")
    print("Artifacts loaded successfully.")
except Exception as e:
    print(f"Error loading artifacts: {e}")
    exit(1)

# Replicate Preprocessing Logic from app.py
def get_age_bin(age):
    if age < 25: return '0'
    elif age < 35: return '1'
    elif age < 45: return '2'
    elif age < 55: return '3'
    else: return '4'

def get_capital_bin(cap):
    if cap == 0: return '0'
    elif cap < 5000: return '1'
    elif cap < 10000: return '2'
    elif cap < 20000: return '3'
    else: return '4'

def get_hours_bin(hours):
    if hours < 35: return '0'
    elif hours < 40: return '1'
    elif hours == 40: return '2'
    elif hours < 50: return '3'
    else: return '4'

def preprocess_input(data):
    binned_data = {
        'age': get_age_bin(data['age']),
        'workclass': data['workclass'],
        'education': data['education'],
        'marital-status': data['marital-status'],
        'occupation': data['occupation'],
        'relationship': data['relationship'],
        'race': data['race'],
        'capitalgain': get_capital_bin(data['capital-gain']),
        'capitalloss': get_capital_bin(data['capital-loss']),
        'hoursperweek': get_hours_bin(data['hours-per-week']),
        'native-country': data['native-country']
    }
    
    df_to_encode = pd.DataFrame([binned_data])
    encoded_array = encoder.transform(df_to_encode)
    encoded_df = pd.DataFrame(encoded_array, columns=encoder.get_feature_names_out())
    
    final_df = encoded_df.copy()
    final_df['fnlwgt'] = data['fnlwgt']
    final_df['education-num'] = data['education-num']
    
    for col in model_features:
        if col not in final_df.columns:
            final_df[col] = 0
            
    return final_df[model_features]

# Test Data
input_data = {
    'age': 30,
    'workclass': 'Private',
    'education': 'Bachelors',
    'marital-status': 'Never-married',
    'occupation': 'Tech-support',
    'relationship': 'Not-in-family',
    'race': 'White',
    'capital-gain': 0,
    'capital-loss': 0,
    'hours-per-week': 40,
    'native-country': 'United-States',
    'fnlwgt': 100000,
    'education-num': 13,
    'sex': 'Male'
}

print("Preprocessing data...")
try:
    processed_df = preprocess_input(input_data)
    print("Data preprocessed.")
    print("Shape:", processed_df.shape)
    # print("Columns:", processed_df.columns.tolist())
except Exception as e:
    print(f"Error in preprocessing: {e}")
    exit(1)

print("Predicting...")
try:
    pred = model.predict(processed_df)[0]
    proba = model.predict_proba(processed_df)[0]
    print(f"Prediction: {pred}")
    print(f"Probability: {proba}")
except Exception as e:
    print(f"Error in prediction: {e}")
    exit(1)
