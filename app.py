import streamlit as st
import joblib
import numpy as np
import pandas as pd


# Load preprocess and model from MLflow
# Load preprocessor
scaler = joblib.load("artifacts/scaler.pkl")
model = joblib.load("artifacts/model.pkl")

def main():
    st.title('Machine Learning Heart Attack Detection Model Deployment')

    # All inputs follow the feature columns in Heart Attack Data Set.csv
    age = st.number_input('age', min_value=1, max_value=120, value=50, step=1)
    sex = st.selectbox('sex', options=[0, 1])
    cp = st.selectbox('cp', options=[0, 1, 2, 3])
    trestbps = st.number_input('trestbps', min_value=80, max_value=250, value=120, step=1)
    chol = st.number_input('chol', min_value=100, max_value=600, value=200, step=1)
    fbs = st.selectbox('fbs', options=[0, 1])
    restecg = st.selectbox('restecg', options=[0, 1, 2])
    thalach = st.number_input('thalach', min_value=60, max_value=250, value=150, step=1)
    exang = st.selectbox('exang', options=[0, 1])
    oldpeak = st.number_input('oldpeak', min_value=0.0, max_value=10.0, value=1.0, step=0.1)
    slope = st.selectbox('slope', options=[0, 1, 2])
    ca = st.selectbox('ca', options=[0, 1, 2, 3, 4])
    thal = st.selectbox('thal', options=[0, 1, 2, 3])
    
    if st.button('Make Prediction'):
        features = [ age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal]
        result = make_prediction(features)
        st.success(f'The prediction is: {result}')

def make_prediction(features):
    # Use the loaded model to make predictions
    # Replace this with the actual code for your model
    input_array = np.array(features).reshape(1, -1)
    X_scaled = scaler.transform(input_array)
    prediction = model.predict(X_scaled)
    prediction = "Heart Attack Detected" if prediction[0] == 1 else "No Heart Attack Detected"

    return prediction

if __name__ == '__main__':
    main()

