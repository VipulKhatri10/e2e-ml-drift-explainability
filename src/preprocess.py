import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import os

# Create directories if they don't exist
os.makedirs('../data', exist_ok=True)
os.makedirs('../models', exist_ok=True)

def load_and_preprocess_data():
    print("Downloading clinical dataset...")
    # Using the UCI Heart Disease dataset direct URL
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
    columns = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 
               'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target']
    
    df = pd.read_csv(url, names=columns)

    print("Cleaning data...")
    # Handle missing values (represented as '?' in this dataset)
    df = df.replace('?', pd.NA).dropna()
    
    # Convert features to numeric
    for col in df.columns:
        df[col] = pd.to_numeric(df[col])

    # Binarize the target variable (0 = no disease, 1 = disease present)
    df['target'] = df['target'].apply(lambda x: 1 if x > 0 else 0)

    # Split features and target
    X = df.drop('target', axis=1)
    y = df['target']

    print("Splitting and scaling data...")
    # Split into train and test sets (Reference data for drift detection)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Scale the features
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X.columns)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X.columns)

    # Save the processed data
    X_train_scaled.to_csv('data/X_train.csv', index=False)
    X_test_scaled.to_csv('data/X_test.csv', index=False)
    y_train.to_csv('data/y_train.csv', index=False)
    y_test.to_csv('data/y_test.csv', index=False)

    # Save the scaler for our API later
    joblib.dump(scaler, 'models/scaler.joblib')
    
    print("Preprocessing complete! Data and scaler saved.")

if __name__ == "__main__":
    load_and_preprocess_data()