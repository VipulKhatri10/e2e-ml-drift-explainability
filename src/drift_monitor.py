import pandas as pd
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset
import os

# Define paths
REFERENCE_DATA_PATH = 'data/X_train.csv'
CURRENT_DATA_PATH = 'data/inference_logs.csv'
REPORT_PATH = 'data/drift_report.html'

def generate_drift_report():
    print("Checking for data drift...")
    
    # 1. Load the original training data (Reference)
    try:
        reference_data = pd.read_csv(REFERENCE_DATA_PATH)
    except FileNotFoundError:
        print("Error: Could not find reference data. Did you run preprocess.py?")
        return

    # 2. Load the live API logs (Current)
    try:
        current_data = pd.read_csv(CURRENT_DATA_PATH)
        # Drop the extra columns that weren't in the training data
        current_data = current_data.drop(columns=['timestamp', 'prediction'], errors='ignore')
    except FileNotFoundError:
        print("Error: No inference logs found. Go make some predictions in the Streamlit app first!")
        return

    # 3. Initialize and run the Evidently report
    # We use DataDriftPreset to automatically check all features
    drift_report = Report(metrics=[DataDriftPreset()])
    drift_report.run(reference_data=reference_data, current_data=current_data)
    
    # 4. Save the report as an interactive HTML file
    drift_report.save_html(REPORT_PATH)
    print(f"Success! Drift report generated and saved to: {REPORT_PATH}")
    print("Open this HTML file in your web browser to view the dashboard.")

if __name__ == "__main__":
    generate_drift_report()