from pathlib import Path
import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

preprocessor = joblib.load(MODEL_DIR / "preprocessor.pkl")

models = {
    "Linear Regression": joblib.load(MODEL_DIR / "linear_regression.pkl"),
    "Decision Tree": joblib.load(MODEL_DIR / "decision_tree.pkl"),
    "Random Forest": joblib.load(MODEL_DIR / "random_forest.pkl"),
    "SVR": joblib.load(MODEL_DIR / "svr.pkl"),
    "XGBoost": joblib.load(MODEL_DIR / "xgboost.pkl")
}

def predict_customer(data):

    input_df = pd.DataFrame([data])

    processed_data = preprocessor.transform(input_df)

    predictions = {}

    for name, model in models.items():
        prediction = model.predict(processed_data)[0]
        predictions[name] = round(float(prediction), 2)

    return predictions

