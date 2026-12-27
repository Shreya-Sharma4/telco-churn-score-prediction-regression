import pandas as pd
from ml.logger import logger
from ml.exceptions import ProjectException

class DataPreprocessing:

    def convert_data_types(self, df):
        try:
            logger.info("Data type conversion started")
            df["Total Charges"] = pd.to_numeric(df["Total Charges"].str.strip(), errors="coerce")
            logger.info("Data type conversion completed")
            return df
        except Exception as e:
            logger.exception("Data type conversion failed")
            raise ProjectException(f"Data type conversion failed: {e}") from e

    def handle_missing_values(self, df):
        try:
            logger.info("Handling missing values started")
            df["Total Charges"] = df["Total Charges"].fillna(0)
            logger.info("Missing values handled successfully")
            return df
        except Exception as e:
            logger.exception("Handling missing values failed")
            raise ProjectException(f"Handling missing values failed: {e}") from e

    def remove_irrelevant_columns(self, df):
        try:
            logger.info("Removing irrelevant columns started")
            columns_to_drop = [
                "CustomerID",
                "Count",
                "Country",
                "State",
                "Churn Label",
                "Churn Value",
                "Churn Reason",
                "Lat Long",
                "City",
                "Zip Code",
                "Latitude",
                "Longitude"
            ]
            df = df.drop(columns=columns_to_drop)
            logger.info("Irrelevant columns removed successfully")
            return df
        except Exception as e:
            logger.exception("Removing irrelevant columns failed")
            raise ProjectException(f"Column removal failed: {e}") from e
    

    def identify_categorical_columns(self, df):
        try:
            logger.info("Identifying categorical columns")
            categorical_columns = df.select_dtypes(include=["object", "category"]).columns
            for column in categorical_columns:
                logger.info(
                    f"{column}: {df[column].nunique()} unique values"
                )
            return categorical_columns
        except Exception as e:
            logger.exception("Categorical column identification failed")
            raise ProjectException(f"Categorical identification failed: {e}") from e