from pathlib import Path
from ml.data_ingestion.load_data import DataIngestion
from ml.eda.analysis import EDA
from ml.preprocessing.clean_data import DataPreprocessing
from ml.training.train_test_split import DataSplitter
from ml.preprocessing.feature_pipeline import FeaturePreprocessor
import numpy as np
from ml.logger import logger
from ml.training.model_trainer import ModelTrainer
from ml.evaluation.model_evaluation import ModelEvaluation
from ml.evaluation.cross_validation import CrossValidation
from ml.exceptions import ProjectException
import joblib


logger.info("Regression project started")
# Dataset path
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "raw" / "Telco_customer_churn.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

# Load dataset
ingestion = DataIngestion()
df = ingestion.load_data(DATA_PATH)

# Perform EDA
try:
    eda = EDA()
    eda.dataset_overview(df)
    eda.missing_values(df)
    eda.statistical_analysis(df)
    eda.duplicate_analysis(df)
    eda.categorical_analysis(df)
    eda.numerical_analysis(df)
    eda.correlation_analysis(df)

except Exception as e:
    logger.exception("EDA failed")
    raise ProjectException(f"EDA failed: {e}") from e


#data preprocessing
preprocessing = DataPreprocessing()
df = preprocessing.convert_data_types(df)
print("\nTotal Charges Data Type:", df["Total Charges"].dtype)
print("Missing Total Charges:", df["Total Charges"].isnull().sum())

df = preprocessing.handle_missing_values(df)
print("\nMissing Values After Handling:")
print(df.isnull().sum()[df.isnull().sum() > 0])

df = preprocessing.remove_irrelevant_columns(df)
print("\nRemaining Columns:")
print(df.columns.tolist())
print("\nUpdated Dataset Shape:", df.shape)

preprocessing.identify_categorical_columns(df)

# Visualizations
eda.plot_numerical_distributions(df)
eda.plot_boxplots(df)
eda.plot_correlation_heatmap(df)

# Separate features and target
X = df.drop(columns=["Churn Score"])
y = df["Churn Score"]
print("\nFeatures Shape:", X.shape)
print("Target Shape:", y.shape)

# Train-test split
splitter = DataSplitter()
X_train, X_test, y_train, y_test = splitter.split_data(X, y)
print("\nTraining Features:", X_train.shape)
print("Testing Features:", X_test.shape)
print("Training Target:", y_train.shape)
print("Testing Target:", y_test.shape)


# Feature Preprocessing
preprocessor = FeaturePreprocessor.create_preprocessor()

# Fit on training data and transform
X_train_processed = preprocessor.fit_transform(X_train)

# Transform testing data
X_test_processed = preprocessor.transform(X_test)
logger.info("Feature transformation completed")
logger.info(f"Processed training shape: {X_train_processed.shape}")
logger.info(f"Processed testing shape: {X_test_processed.shape}")

print("Processed Training Shape:", X_train_processed.shape)
print("Processed Testing Shape:", X_test_processed.shape)
print("Training contains NaN:", np.isnan(X_train_processed).any())
print("Testing contains NaN:", np.isnan(X_test_processed).any())


trainer = ModelTrainer()
evaluator = ModelEvaluation()
cross_validator = CrossValidation()
results = []

# Linear Regression Cross-Validation
linear_cv_model = trainer.get_linear_regression()

cv_scores, mean_cv_score = cross_validator.perform_cross_validation(
    linear_cv_model,
    X_train_processed,
    y_train
)

print("\nLinear Regression Cross-Validation:")
print("Fold Scores:", cv_scores)
print("Mean CV R2:", mean_cv_score)

# Decision Tree Cross-Validation
decision_tree_cv_model = trainer.get_decision_tree()
dt_scores, dt_mean_score = cross_validator.perform_cross_validation(
    decision_tree_cv_model, X_train_processed, y_train
)

print("\nDecision Tree Cross-Validation:")
print("Fold Scores:", dt_scores)
print("Mean CV R2:", dt_mean_score)


# Random Forest Cross-Validation
random_forest_cv_model = trainer.get_random_forest()
rf_scores, rf_mean_score = cross_validator.perform_cross_validation(
    random_forest_cv_model, X_train_processed, y_train
)

print("\nRandom Forest Cross-Validation:")
print("Fold Scores:", rf_scores)
print("Mean CV R2:", rf_mean_score)


# SVR Cross-Validation
svr_cv_model = trainer.get_svr()
svr_scores, svr_mean_score = cross_validator.perform_cross_validation(
    svr_cv_model, X_train_processed, y_train
)

print("\nSVR Cross-Validation:")
print("Fold Scores:", svr_scores)
print("Mean CV R2:", svr_mean_score)


# XGBoost Cross-Validation
xgboost_cv_model = trainer.get_xgboost()
xgb_scores, xgb_mean_score = cross_validator.perform_cross_validation(
    xgboost_cv_model, X_train_processed, y_train
)

print("\nXGBoost Cross-Validation:")
print("Fold Scores:", xgb_scores)
print("Mean CV R2:", xgb_mean_score)


linear_model = trainer.train_linear_regression(
    X_train_processed, y_train
)
print("Linear Regression model trained successfully.")

mae, mse, r2 = evaluator.evaluate_model(
    linear_model,
    X_test_processed,
    y_test
)
results.append({
    "Model": "Linear Regression",
    "Mean CV R2": mean_cv_score,
    "Test MAE": mae,
    "Test MSE": mse,
    "Test R2": r2
})

print("\nLinear Regression Results:")
print("MAE:", mae)
print("MSE:", mse)
print("R2 Score:", r2)


decision_tree_model = trainer.train_decision_tree(
    X_train_processed,
    y_train
)

print("Decision Tree model trained successfully.")

mae, mse, r2 = evaluator.evaluate_model(
    decision_tree_model,
    X_test_processed,
    y_test
)
results.append({
    "Model": "Decision Tree",
    "Mean CV R2": dt_mean_score,
    "Test MAE": mae,
    "Test MSE": mse,
    "Test R2": r2
})

print("\nDecision Tree Results:")
print("MAE:", mae)
print("MSE:", mse)
print("R2 Score:", r2)

random_forest_model = trainer.train_random_forest(
    X_train_processed,
    y_train
)

print("Random Forest model trained successfully.")

mae, mse, r2 = evaluator.evaluate_model(
    random_forest_model,
    X_test_processed,
    y_test
)
results.append({
    "Model": "Random Forest",
    "Mean CV R2": rf_mean_score,
    "Test MAE": mae,
    "Test MSE": mse,
    "Test R2": r2
})

print("\nRandom Forest Results:")
print("MAE:", mae)
print("MSE:", mse)
print("R2 Score:", r2)

svr_model = trainer.train_svr(
    X_train_processed,
    y_train
)

print("SVR model trained successfully.")

mae, mse, r2 = evaluator.evaluate_model(
    svr_model,
    X_test_processed,
    y_test
)
results.append({
    "Model": "SVR",
    "Mean CV R2": svr_mean_score,
    "Test MAE": mae,
    "Test MSE": mse,
    "Test R2": r2
})

print("\nSVR Results:")
print("MAE:", mae)
print("MSE:", mse)
print("R2 Score:", r2)

xgboost_model = trainer.train_xgboost(
    X_train_processed,
    y_train
)

print("XGBoost model trained successfully.")

mae, mse, r2 = evaluator.evaluate_model(
    xgboost_model,
    X_test_processed,
    y_test
)
results.append({
    "Model": "XGBoost",
    "Mean CV R2": xgb_mean_score,
    "Test MAE": mae,
    "Test MSE": mse,
    "Test R2": r2
})

print("\nXGBoost Results:")
print("MAE:", mae)
print("MSE:", mse)
print("R2 Score:", r2)

evaluator.compare_models(results)
logger.info("Regression project pipeline completed successfully")

# Save preprocessing transformer
joblib.dump(preprocessor, MODEL_DIR / "preprocessor.pkl")

# Save trained models
joblib.dump(linear_model, MODEL_DIR / "linear_regression.pkl")
joblib.dump(decision_tree_model, MODEL_DIR / "decision_tree.pkl")
joblib.dump(random_forest_model, MODEL_DIR / "random_forest.pkl")
joblib.dump(svr_model, MODEL_DIR / "svr.pkl")
joblib.dump(xgboost_model, MODEL_DIR / "xgboost.pkl")

logger.info("All models and preprocessor saved successfully")