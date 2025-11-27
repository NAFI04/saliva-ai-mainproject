import pandas as pd
import joblib
import os

def load_model():
    """
    Loads the trained saliva model from the models directory.
    """
    # Correct path: go 2 levels up to reach the root project folder
    model_path = os.path.join(os.path.dirname(__file__), "../../models/saliva_model.pkl")
    model_path = os.path.abspath(model_path)

    # Check if model exists
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at {model_path}")
    
    # Load and return the model
    return joblib.load(model_path)


def predict_health(model, df):
    """
    Predict health based on the provided DataFrame.
    Ensures column names match and model input format is correct.
    """
    # ✅ Ensure input is a DataFrame
    if not isinstance(df, pd.DataFrame):
        raise ValueError("Input data must be a pandas DataFrame")

    # ✅ Clean column names
    df.columns = [c.strip() for c in df.columns]

    # ✅ Drop 'disease' column if present
    if "disease" in df.columns:
        df = df.drop(columns=["disease"])

    # ✅ Match model’s expected input features
    if hasattr(model, "feature_names_in_"):
        expected = list(model.feature_names_in_)
        missing = [col for col in expected if col not in df.columns]
        if missing:
            raise ValueError(f"Missing columns in CSV: {missing}")
        df = df[expected]

    # ✅ Predict safely
    preds = model.predict(df)
    return preds.tolist()
