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


logger.info("Regression project started")
# Dataset path
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "raw" / "Telco_customer_churn.csv"

# Load dataset
ingestion = DataIngestion()
df = ingestion.load_data(DATA_PATH)

# Perform EDA
eda = EDA()
eda.dataset_overview(df)
eda.missing_values(df)
eda.statistical_analysis(df)
eda.duplicate_analysis(df)
eda.categorical_analysis(df)
eda.numerical_analysis(df)
eda.correlation_analysis(df)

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
# eda.plot_numerical_distributions(df)
# eda.plot_boxplots(df)
# eda.plot_correlation_heatmap(df)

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

logger.info("Regression project pipeline completed successfully")


trainer = ModelTrainer()

linear_model = trainer.train_linear_regression(
    X_train_processed, y_train
)
print("Linear Regression model trained successfully.")


evaluator = ModelEvaluation()

mae, mse, r2 = evaluator.evaluate_model(
    linear_model,
    X_test_processed,
    y_test
)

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

print("\nXGBoost Results:")
print("MAE:", mae)
print("MSE:", mse)
print("R2 Score:", r2)