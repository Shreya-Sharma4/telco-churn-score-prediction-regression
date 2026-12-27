from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from ml.logger import logger
from ml.exceptions import ProjectException

class FeaturePreprocessor:

    categorical_features = [
        "Gender",
        "Senior Citizen",
        "Partner",
        "Dependents",
        "Phone Service",
        "Multiple Lines",
        "Internet Service",
        "Online Security",
        "Online Backup",
        "Device Protection",
        "Tech Support",
        "Streaming TV",
        "Streaming Movies",
        "Contract",
        "Paperless Billing",
        "Payment Method"
    ]

    numerical_features = [
        "Tenure Months",
        "Monthly Charges",
        "Total Charges",
        "CLTV"
    ]

    @classmethod
    def create_preprocessor(cls):

        try:
            logger.info("Feature preprocessing pipeline creation started")
            numerical_transformer = StandardScaler()

            categorical_transformer = OneHotEncoder(
                handle_unknown="ignore"
            )

            preprocessor = ColumnTransformer(
                transformers=[
                    ("num", numerical_transformer, cls.numerical_features),
                    ("cat", categorical_transformer, cls.categorical_features)
                ]
            )
            logger.info("Feature preprocessing pipeline created successfully")
            return preprocessor
        except Exception as e:
            logger.exception("Feature preprocessing pipeline creation failed")
            raise ProjectException(
                f"Feature preprocessing pipeline creation failed: {e}"
            ) from e