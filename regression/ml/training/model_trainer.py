from sklearn.linear_model import LinearRegression
from ml.logger import logger

class ModelTrainer:
    def train_linear_regression(self, X_train, y_train):
        logger.info("Linear Regression training started")
        model = LinearRegression()
        model.fit(X_train, y_train)
        logger.info("Linear Regression training completed successfully")
        return model