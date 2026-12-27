from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from xgboost import XGBRegressor
from ml.logger import logger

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
        logger.info("Linear Regression training started")
        model = LinearRegression()
        model.fit(X_train, y_train)
        logger.info("Linear Regression training completed successfully")
        return model

    def train_decision_tree(self, X_train, y_train):
        logger.info("Decision Tree training started")

        model = DecisionTreeRegressor(random_state=42)
        model.fit(X_train, y_train)

        logger.info("Decision Tree training completed successfully")

        return model

    def train_random_forest(self, X_train, y_train):
        logger.info("Random Forest training started")

        model = RandomForestRegressor(random_state=42)
        model.fit(X_train, y_train)

        logger.info("Random Forest training completed successfully")

        return model

    def train_svr(self, X_train, y_train):
        logger.info("SVR training started")

        model = SVR()
        model.fit(X_train, y_train)

        logger.info("SVR training completed successfully")

        return model

    def train_xgboost(self, X_train, y_train):
        logger.info("XGBoost training started")

        model = XGBRegressor(
            random_state=42,
            objective="reg:squarederror"
        )
        model.fit(X_train, y_train)

        logger.info("XGBoost training completed successfully")

        return model 