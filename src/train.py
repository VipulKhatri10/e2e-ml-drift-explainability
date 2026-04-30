import pandas as pd
import xgboost as xgb
from sklearn.metrics import accuracy_score, classification_report
import joblib

def train_model():
    print("Loading processed data...")
    # Load the data we saved in the previous step
    X_train = pd.read_csv('data/X_train.csv')
    y_train = pd.read_csv('data/y_train.csv')
    X_test = pd.read_csv('data/X_test.csv')
    y_test = pd.read_csv('data/y_test.csv')

    print("Initializing XGBoost model...")
    # Setting up the classifier with some standard, robust hyperparameters
    model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.1,
        random_state=42,
        eval_metric='logloss'
    )

    print("Training model...")
    # .values.ravel() converts the y_train column into the 1D array XGBoost expects
    model.fit(X_train, y_train.values.ravel())

    print("Evaluating model...")
    predictions = model.predict(X_test)
    acc = accuracy_score(y_test, predictions)
    
    print(f"\n--- Model Performance ---")
    print(f"Accuracy: {acc * 100:.2f}%\n")
    print("Classification Report:")
    print(classification_report(y_test, predictions))
    print("-------------------------\n")

    print("Saving model for deployment...")
    # Save the trained model to our models directory
    joblib.dump(model, 'models/xgboost_model.joblib')
    print("Success! Model saved to 'models/xgboost_model.joblib'")

if __name__ == "__main__":
    train_model()