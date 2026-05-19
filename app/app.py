import streamlit as st
import numpy as np
import pandas as pd
import joblib
from sklearn.datasets import load_breast_cancer

st.set_page_config(page_title="Breast Cancer Detection", page_icon="🎗️", layout="wide")

st.title("🎗️ Breast Cancer Detection")
st.markdown("""
This app uses machine learning to predict whether a breast tumor is **malignant** (cancerous) or **benign** (non-cancerous).
""")

data = load_breast_cancer()
feature_names = data.feature_names

st.sidebar.header("Enter Tumor Characteristics")

def user_input_features():
    features = {}
    for feature in feature_names:
        min_val = float(data.data[:, feature_names.tolist().index(feature)].min())
        max_val = float(data.data[:, feature_names.tolist().index(feature)].max())
        mean_val = float(data.data[:, feature_names.tolist().index(feature)].mean())
        features[feature] = st.sidebar.slider(feature, min_val, max_val, mean_val)
    return pd.DataFrame([features])

input_df = user_input_features()

st.subheader("Input Features")
st.write(input_df.T)

try:
    model_data = joblib.load("../models/best_model.joblib")
    if isinstance(model_data, tuple):
        model, scaler = model_data
        input_scaled = scaler.transform(input_df)
        prediction = model.predict(input_scaled)
        prediction_proba = model.predict_proba(input_scaled)
    else:
        model = model_data
        prediction = model.predict(input_df)
        prediction_proba = model.predict_proba(input_df)
    
    st.subheader("Prediction")
    if prediction[0] == 1:
        st.success("✅ The tumor is predicted to be **BENIGN** (non-cancerous)")
    else:
        st.error("⚠️ The tumor is predicted to be **MALIGNANT** (cancerous)")
    
    st.subheader("Prediction Probability")
    proba_df = pd.DataFrame({
        "Diagnosis": ["Malignant", "Benign"],
        "Probability": [prediction_proba[0][0], prediction_proba[0][1]]
    })
    st.bar_chart(proba_df.set_index("Diagnosis"))
    
except FileNotFoundError:
    st.warning("⚠️ Model file not found. Please run the Jupyter notebook first to train and save the model.")
