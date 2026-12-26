from sklearn.model_selection import train_test_split
from ml.logger import logger
from ml.exceptions import ProjectException

class DataSplitter:

    def split_data(self, X, y):
        try:
            logger.info("Train-test splitting started")
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            logger.info("Train-test splitting completed")
            logger.info(f"Training features shape: {X_train.shape}")
            logger.info(f"Testing features shape: {X_test.shape}")
            logger.info(f"Training target shape: {y_train.shape}")
            logger.info(f"Testing target shape: {y_test.shape}")
            return X_train, X_test, y_train, y_test
        except Exception as e:
            logger.exception("Train-test splitting failed")
            raise ProjectException(
                f"Train-test splitting failed: {e}"
            ) from e