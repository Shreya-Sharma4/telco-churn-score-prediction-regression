from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from xgboost import XGBRegressor
from ml.logger import logger
from ml.exceptions import ProjectException

class ModelTrainer:

    def get_linear_regression(self):
        return LinearRegression()
    
    def get_decision_tree(self):
        return DecisionTreeRegressor(random_state=42)

    def get_random_forest(self):
        return RandomForestRegressor(random_state=42)

    def get_svr(self):
        return SVR()

    def get_xgboost(self):
        return XGBRegressor(
            random_state=42,
            objective="reg:squarederror"
        )

    def train_linear_regression(self, X_train, y_train):
        try:
            logger.info("Linear Regression training started")
            model = LinearRegression()
            model.fit(X_train, y_train)
            logger.info("Linear Regression training completed successfully")
            return model
        except Exception as e:
            logger.exception("Linear Regression training failed")
            raise ProjectException(f"Linear Regression training failed: {e}") from e

    def train_decision_tree(self, X_train, y_train):
        try:
            logger.info("Decision Tree training started")

            model = DecisionTreeRegressor(random_state=42)
            model.fit(X_train, y_train)

            logger.info("Decision Tree training completed successfully")

            return model
        except Exception as e:
            logger.exception("Decision Tree training failed")
            raise ProjectException(f"Decision Tree training failed: {e}") from e

    def train_random_forest(self, X_train, y_train):
        try:
            logger.info("Random Forest training started")

            model = RandomForestRegressor(random_state=42)
            model.fit(X_train, y_train)

            logger.info("Random Forest training completed successfully")

            return model
        except Exception as e:
            logger.exception("Random Forest training failed")
            raise ProjectException(f"Random Forest training failed: {e}") from e

    def train_svr(self, X_train, y_train):
        try:
            logger.info("SVR training started")

            model = SVR()
            model.fit(X_train, y_train)

            logger.info("SVR training completed successfully")

            return model
        except Exception as e:
            logger.exception("SVR training failed")
            raise ProjectException(f"SVR training failed: {e}") from e        

    def train_xgboost(self, X_train, y_train):
        try:
            logger.info("XGBoost training started")

            model = XGBRegressor(
                random_state=42,
                objective="reg:squarederror"
            )
            model.fit(X_train, y_train)

            logger.info("XGBoost training completed successfully")

            return model 
        except Exception as e:
            logger.exception("XGBoost training failed")
            raise ProjectException(f"XGBoost training failed: {e}") from e