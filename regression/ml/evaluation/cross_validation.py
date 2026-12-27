from sklearn.model_selection import cross_val_score
from ml.logger import logger
from ml.exceptions import ProjectException


class CrossValidation:

    def perform_cross_validation(self, model, X_train, y_train):
        try:
            logger.info("Starting 5-fold cross-validation")

            scores = cross_val_score(
                model,
                X_train,
                y_train,
                cv=5,
                scoring="r2"
            )

            mean_score = scores.mean()

            logger.info(f"Cross-validation scores: {scores}")
            logger.info(f"Mean cross-validation R2: {mean_score}")
            return scores, mean_score
        
        except Exception as e:
            logger.exception("Cross-validation failed")
            raise ProjectException(f"Cross-validation failed: {e}") from e