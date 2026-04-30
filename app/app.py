import streamlit as st
import requests
import shap
import matplotlib.pyplot as plt
import numpy as np

# Set the layout of the web page
st.set_page_config(page_title="Heart Disease Predictor", layout="wide")

st.title("🫀 Heart Disease Prediction & Explainability")
st.markdown("Enter patient details below to get a prediction and see the AI's reasoning.")

# Create three columns for a clean form layout
col1, col2, col3 = st.columns(3)

with col1:
    age = st.number_input("Age", min_value=1, max_value=120, value=63)
    sex = st.selectbox("Sex (1=Male, 0=Female)", [1, 0])
    cp = st.selectbox("Chest Pain Type (0-3)", [0, 1, 2, 3])
    trestbps = st.number_input("Resting Blood Pressure", min_value=50, max_value=250, value=145)
    chol = st.number_input("Cholesterol", min_value=100, max_value=600, value=233)

with col2:
    fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl (1=True, 0=False)", [1, 0])
    restecg = st.selectbox("Resting ECG (0-2)", [0, 1, 2])
    thalach = st.number_input("Max Heart Rate", min_value=50, max_value=250, value=150)
    exang = st.selectbox("Exercise Induced Angina (1=Yes, 0=No)", [1, 0])

with col3:
    oldpeak = st.number_input("ST Depression", min_value=0.0, max_value=10.0, value=2.3, step=0.1)
    slope = st.selectbox("Slope of ST Segment (0-2)", [0, 1, 2])
    ca = st.selectbox("Number of Major Vessels (0-3)", [0, 1, 2, 3])
    thal = st.selectbox("Thalassemia (1=Normal, 2=Fixed, 3=Reversable)", [1, 2, 3])

# The Predict Button
if st.button("Predict Heart Disease Risk", type="primary"):
    # 1. Bundle the data into a dictionary
    payload = {
        "age": age, "sex": sex, "cp": cp, "trestbps": trestbps,
        "chol": chol, "fbs": fbs, "restecg": restecg, "thalach": thalach,
        "exang": exang, "oldpeak": oldpeak, "slope": slope, "ca": ca, "thal": thal
    }

    # 2. Send the data to your FastAPI backend
    try:
        # We use st.spinner to show a loading animation
        with st.spinner('Analyzing patient data...'):
            response = requests.post("http://127.0.0.1:8000/predict", json=payload)
            response.raise_for_status() # Check for errors
            data = response.json()
        
        # 3. Display the Prediction
        st.markdown("---")
        st.subheader("Prediction Results")
        
        if data["prediction"] == 1:
            st.error(f"🚨 **High Risk** of Heart Disease Detected (Probability: {data['disease_probability']:.2%})")
        else:
            st.success(f"✅ **Low Risk** of Heart Disease (Probability: {data['disease_probability']:.2%})")
        
        # 4. Display the SHAP Explanation Plot
        st.subheader("Why did the AI make this decision?")
        st.markdown("Features pushing the prediction higher are in red. Features pushing it lower are in blue.")
        
        # Reconstruct the SHAP Explanation object from the API response
        # FIXED: Converted the standard list into a NumPy array
        shap_values = np.array(data["shap_values"])
        base_value = data["base_value"]
        feature_names = list(payload.keys())
        feature_values = list(payload.values())
        
        explanation = shap.Explanation(
            values=shap_values, 
            base_values=base_value, 
            data=feature_values, 
            feature_names=feature_names
        )
        
        # Draw the plot
        fig, ax = plt.subplots(figsize=(10, 4))
        shap.plots.waterfall(explanation, show=False)
        st.pyplot(fig)
        
    except requests.exceptions.ConnectionError:
        st.error("Error connecting to API. Is your FastAPI server running in the other terminal?")