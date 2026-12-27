from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from ml.logger import logger
import pandas as pd

class ModelEvaluation:

    def evaluate_model(self, model, X_test, y_test):

        logger.info("Model evaluation started")

        y_pred = model.predict(X_test)

        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        logger.info("Model evaluation completed")

        return mae, mse, r2

    def compare_models(self, results):

        comparison = pd.DataFrame(results)

        print("\n--- Model Comparison ---")
        print(comparison.to_string(index=False))

        return comparison