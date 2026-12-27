from sklearn.model_selection import cross_val_score
from ml.logger import logger


class CrossValidation:

    def perform_cross_validation(self, model, X_train, y_train):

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