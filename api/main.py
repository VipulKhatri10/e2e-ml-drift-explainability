from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import joblib
import shap
import os
import csv
from datetime import datetime

# Initialize FastAPI app
app = FastAPI(
    title="Heart Disease Prediction API",
    description="End-to-End ML API with XGBoost and SHAP Explainability",
    version="1.0.0"
)

# Bulletproof path resolution for Windows/Mac/Linux
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'xgboost_model.joblib')
SCALER_PATH = os.path.join(BASE_DIR, 'models', 'scaler.joblib')
LOG_FILE_PATH = os.path.join(BASE_DIR, 'data', 'inference_logs.csv')

try:
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    # Initialize SHAP explainer for the XGBoost model
    explainer = shap.TreeExplainer(model)
except Exception as e:
    print(f"Error loading models. Details: {e}")

# Define the input data schema using Pydantic
class PatientData(BaseModel):
    age: float
    sex: float
    cp: float
    trestbps: float
    chol: float
    fbs: float
    restecg: float
    thalach: float
    exang: float
    oldpeak: float
    slope: float
    ca: float
    thal: float

def log_inference_data(data_dict, prediction):
    """Logs incoming requests to a CSV for drift detection later."""
    file_exists = os.path.isfile(LOG_FILE_PATH)
    
    # Add timestamp and prediction to the log
    log_entry = {**data_dict, "timestamp": datetime.now().isoformat(), "prediction": prediction}
    
    with open(LOG_FILE_PATH, mode='a', newline='') as f:
        # Get headers from the first dictionary
        writer = csv.DictWriter(f, fieldnames=log_entry.keys())
        if not file_exists:
            writer.writeheader()
        writer.writerow(log_entry)

@app.get("/")
def home():
    return {"message": "Heart Disease ML API is running. Go to /docs to test it."}

# Fixed the typo here! Changed @app.app.post to @app.post
@app.post("/predict")
def predict(patient: PatientData):
    try:
        # Convert input data to DataFrame
        data_dict = patient.dict()
        df = pd.DataFrame([data_dict])
        
        # Scale the features using our saved scaler
        df_scaled = pd.DataFrame(scaler.transform(df), columns=df.columns)
        
        # Make prediction
        prediction = model.predict(df_scaled)[0]
        probability = model.predict_proba(df_scaled)[0][1] # Probability of class 1
        
        # Calculate SHAP values for explainability
        shap_values = explainer.shap_values(df_scaled)
        
        # Log the data for drift detection
        log_inference_data(data_dict, int(prediction))
        
        return {
            "prediction": int(prediction),
            "disease_probability": float(probability),
            "shap_values": shap_values[0].tolist(),
            "base_value": float(explainer.expected_value),
            "status": "success"
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))