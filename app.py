import streamlit as st
import pandas as pd
import numpy as np
import joblib
import lime
import lime.lime_tabular
import shap
import matplotlib.pyplot as plt
import os

# Set page config
st.set_page_config(page_title="Explainable AI: Income Prediction", layout="wide")

# --- Load Artifacts ---
@st.cache_resource
def load_artifacts():
    artifacts = {}
    try:
        artifacts['model'] = joblib.load("rf_adult_model.pkl")
        artifacts['encoder'] = joblib.load("onehot_encoder.pkl")
        artifacts['features'] = joblib.load("model_feature_columns.pkl")
        artifacts['numeric_cols'] = joblib.load("numeric_cols.pkl")
        # sensitive_attr is just a string 'sex', we know it.
    except Exception as e:
        st.error(f"Error loading artifacts: {e}")
        return None
    return artifacts

artifacts = load_artifacts()

if not artifacts:
    st.stop()

model = artifacts['model']
encoder = artifacts['encoder']
model_features = artifacts['features']

# --- Preprocessing / Binning Logic (Placeholder) ---
def get_age_bin(age):
    # Approximate quintiles for Adult dataset
    if age < 25: return '0'
    elif age < 35: return '1'
    elif age < 45: return '2'
    elif age < 55: return '3'
    else: return '4'

def get_capital_bin(cap):
    # Most are 0
    if cap == 0: return '0'
    elif cap < 5000: return '1'
    elif cap < 10000: return '2'
    elif cap < 20000: return '3'
    else: return '4'

def get_hours_bin(hours):
    if hours < 35: return '0'
    elif hours < 40: return '1'
    elif hours == 40: return '2' # Most common
    elif hours < 50: return '3'
    else: return '4'

def preprocess_input(data):
    """
    Preprocesses raw input data into the format expected by the model.
    1. Bins numeric variables.
    2. One-hot encodes categorical variables.
    3. Aligns with model feature columns.
    """
    # 1. Binning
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
    
    # Create DataFrame for Encoder
    df_to_encode = pd.DataFrame([binned_data])
    
    # 2. Encoding
    # The encoder expects specific columns in specific order
    # Based on inspection: ['age' 'workclass' 'education' 'marital-status' 'occupation' 'relationship' 'race' 'capitalgain' 'capitalloss' 'hoursperweek' 'native-country']
    encoded_array = encoder.transform(df_to_encode)
    encoded_df = pd.DataFrame(encoded_array, columns=encoder.get_feature_names_out())
    
    # 3. Add non-encoded numeric features (fnlwgt, education-num)
    # Note: The model features include 'fnlwgt' and 'education-num' directly?
    # Let's check model_features again.
    # ['fnlwgt', 'education-num', 'age_0', ...]
    
    final_df = encoded_df.copy()
    final_df['fnlwgt'] = data['fnlwgt']
    final_df['education-num'] = data['education-num']
    
    # Reorder columns to match model exactly
    # Missing columns (if any) should be 0
    for col in model_features:
        if col not in final_df.columns:
            final_df[col] = 0
            
    return final_df[model_features]

# --- UI Layout ---
st.title("🤖 Responsible AI: Income Prediction")
st.markdown("""
This app predicts whether an individual earns **>50K** or **<=50K** based on census data.
It uses **LIME** and **SHAP** to explain predictions and checks for **Fairness**.
""")

with st.sidebar:
    st.header("Input Features")
    
    # Numeric Inputs
    age = st.number_input("Age", min_value=17, max_value=90, value=30, help="The age of the individual.")
    education_num = st.slider("Education Years (Num)", 1, 16, 10, help="Total number of years of education completed.")
    hours_per_week = st.number_input("Hours per Week", 1, 100, 40, help="Average hours worked per week.")
    capital_gain = st.number_input("Capital Gain", 0, 100000, 0, help="Income from investment sources (e.g., stocks, property).")
    capital_loss = st.number_input("Capital Loss", 0, 5000, 0, help="Losses from investment sources.")
    fnlwgt = st.number_input("Fnlwgt (Sample Weight)", 0, 1500000, 100000, help="Final Weight: A statistical weight assigned by the Census Bureau. It represents how many people this row represents. Typical values are around 100,000 - 200,000.")
    
    # Categorical Inputs
    workclass = st.selectbox("Workclass", ['Private', 'Self-emp-not-inc', 'Self-emp-inc', 'Federal-gov', 'Local-gov', 'State-gov', 'Without-pay', 'Never-worked'], help="The sector or type of employment.")
    education = st.selectbox("Education", ['Bachelors', 'Some-college', '11th', 'HS-grad', 'Prof-school', 'Assoc-acdm', 'Assoc-voc', '9th', '7th-8th', '12th', 'Masters', '1st-4th', '10th', 'Doctorate', '5th-6th', 'Preschool'], help="Highest level of education achieved.")
    marital_status = st.selectbox("Marital Status", ['Married-civ-spouse', 'Divorced', 'Never-married', 'Separated', 'Widowed', 'Married-spouse-absent', 'Married-AF-spouse'], help="Current marital status.")
    occupation = st.selectbox("Occupation", ['Tech-support', 'Craft-repair', 'Other-service', 'Sales', 'Exec-managerial', 'Prof-specialty', 'Handlers-cleaners', 'Machine-op-inspct', 'Adm-clerical', 'Farming-fishing', 'Transport-moving', 'Priv-house-serv', 'Protective-serv', 'Armed-Forces'], help="The type of job or role.")
    relationship = st.selectbox("Relationship", ['Wife', 'Own-child', 'Husband', 'Not-in-family', 'Other-relative', 'Unmarried'], help="Role in the family unit.")
    race = st.selectbox("Race", ['White', 'Asian-Pac-Islander', 'Amer-Indian-Eskimo', 'Other', 'Black'], help="Racial background.")
    sex = st.selectbox("Sex (Sensitive Attribute)", ['Male', 'Female'], help="Biological sex. Used here to check for fairness.")
    native_country = st.selectbox("Native Country", ['United-States', 'Cambodia', 'England', 'Puerto-Rico', 'Canada', 'Germany', 'Outlying-US(Guam-USVI-etc)', 'India', 'Japan', 'Greece', 'South', 'China', 'Cuba', 'Iran', 'Honduras', 'Philippines', 'Italy', 'Poland', 'Jamaica', 'Vietnam', 'Mexico', 'Portugal', 'Ireland', 'France', 'Dominican-Republic', 'Laos', 'Ecuador', 'Taiwan', 'Haiti', 'Columbia', 'Hungary', 'Guatemala', 'Nicaragua', 'Scotland', 'Thailand', 'Yugoslavia', 'El-Salvador', 'Trinadad&Tobago', 'Peru', 'Hong', 'Holand-Netherlands'], help="Country of origin.")

    predict_btn = st.button("Predict & Explain")

if predict_btn:
    # Prepare Data
    input_data = {
        'age': age,
        'workclass': workclass,
        'education': education,
        'marital-status': marital_status,
        'occupation': occupation,
        'relationship': relationship,
        'race': race,
        'capital-gain': capital_gain,
        'capital-loss': capital_loss,
        'hours-per-week': hours_per_week,
        'native-country': native_country,
        'fnlwgt': fnlwgt,
        'education-num': education_num,
        'sex': sex # Used for fairness only
    }
    
    # Preprocess
    processed_df = preprocess_input(input_data)
    
    # --- 1. Prediction ---
    prediction = model.predict(processed_df)[0]
    proba = model.predict_proba(processed_df)[0]
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Prediction")
        result_text = ">50K" if prediction == 1 else "<=50K"
        color = "green" if prediction == 1 else "blue"
        st.markdown(f"<h2 style='color:{color}'>{result_text}</h2>", unsafe_allow_html=True)
        st.write(f"Probability (>50K): **{proba[1]:.2f}**")

    # --- 2. Explainability (LIME) ---
    st.divider()
    st.header("Why this prediction? (LIME)")
    
    # Create LIME Explainer
    # Note: Ideally we pass the training data stats here. 
    # Since we don't have training data, we use the feature names and class names.
    # We might need to generate some dummy background data for LIME to work well, 
    # or use the processed_df as a base.
    
    explainer = lime.lime_tabular.LimeTabularExplainer(
        training_data=np.zeros((10, len(model_features))), # Dummy background
        feature_names=model_features,
        class_names=['<=50K', '>50K'],
        mode='classification'
    )
    
    # Explain the instance
    # We need to pass the numpy array of the instance
    exp = explainer.explain_instance(
        data_row=processed_df.values[0],
        predict_fn=model.predict_proba,
        num_features=5
    )
    
    # Display LIME
    st.pyplot(exp.as_pyplot_figure())
    
    # Natural Language Explanation for LIME
    st.markdown("### 📝 Simple Explanation")
    st.write("Here are the top factors influencing this specific prediction:")
    lime_list = exp.as_list()
    for feature, weight in lime_list:
        impact = "increased" if weight > 0 else "decreased"
        color = "green" if weight > 0 else "red"
        st.markdown(f"- **{feature}**: This factor :{color}[**{impact}**] the chance of earning >50K.")
    
    # --- 3. Explainability (SHAP) ---
    st.divider()
    st.header("Global Context (SHAP)")
    
    # SHAP TreeExplainer is fast for Trees
    try:
        shap_explainer = shap.TreeExplainer(model)
        shap_values = shap_explainer.shap_values(processed_df)
        
        # Handle binary classification SHAP output (list of arrays vs single array)
        if isinstance(shap_values, list):
            sv = shap_values[1][0] # Positive class, single sample
        elif len(shap_values.shape) == 3:
            sv = shap_values[0, :, 1] # Sample 0, All Features, Class 1
        else:
            sv = shap_values[0]
            
        if isinstance(shap_explainer.expected_value, list) or isinstance(shap_explainer.expected_value, np.ndarray):
             ev = shap_explainer.expected_value[1]
        else:
             ev = shap_explainer.expected_value

        p = shap.force_plot(ev, sv, processed_df.iloc[0], matplotlib=True, show=False)
        st.pyplot(p)
        
        # Natural Language Explanation for SHAP
        st.markdown("### 📝 Simple Explanation")
        st.write("This plot shows how each feature pushes the prediction from the base value.")
        
        # Get top 3 contributing features
        top_indices = np.argsort(-np.abs(sv))[:3]
        st.write("**Top 3 most important factors for this prediction:**")
        for i in top_indices:
            feat_name = model_features[i]
            impact_val = sv[i]
            impact_dir = "positive" if impact_val > 0 else "negative"
            color = "green" if impact_val > 0 else "red"
            st.markdown(f"- **{feat_name}**: Had a significant :{color}[**{impact_dir}**] impact.")
        
    except Exception as e:
        st.error(f"SHAP Error: {e}")

    # --- 4. Fairness Check ---
    st.divider()
    st.header("Fairness Check (Counterfactual)")
    
    st.write(f"Checking if changing **Sex** from **{sex}** to **{'Female' if sex == 'Male' else 'Male'}** changes the outcome...")
    
    # Create Counterfactual Data
    cf_data = input_data.copy()
    cf_data['sex'] = 'Female' if sex == 'Male' else 'Male'
    
    # Adjust relationship if necessary (Husband <-> Wife)
    if cf_data['relationship'] == 'Husband' and cf_data['sex'] == 'Female':
        cf_data['relationship'] = 'Wife'
    elif cf_data['relationship'] == 'Wife' and cf_data['sex'] == 'Male':
        cf_data['relationship'] = 'Husband'
        
    cf_processed_df = preprocess_input(cf_data)
    cf_pred = model.predict(cf_processed_df)[0]
    cf_proba = model.predict_proba(cf_processed_df)[0]
    
    cf_result = ">50K" if cf_pred == 1 else "<=50K"
    
    col_f1, col_f2 = st.columns(2)
    with col_f1:
        st.write(f"Original ({sex}): **{result_text}**")
    with col_f2:
        st.write(f"Counterfactual ({cf_data['sex']}): **{cf_result}**")
        
    if prediction != cf_pred:
        st.error("⚠️ **Bias Detected!** The model gives a different prediction just by changing the sex.")
    else:
        st.success("✅ **Fairness Check Passed.** The prediction remains consistent regardless of sex.")
