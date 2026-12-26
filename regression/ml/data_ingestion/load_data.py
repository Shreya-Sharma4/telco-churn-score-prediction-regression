import pandas as pd
from pathlib import Path
from ml.logger import logger
from ml.exceptions import ProjectException

class DataIngestion:
    #To load dataset from the given file path
    def load_data(self, file_path):
        try:
            logger.info("Data ingestion started")
            file_path = Path(file_path)# to create file path object
            if not file_path.exists():
                raise FileNotFoundError(f"Dataset not found: {file_path}")
            df = pd.read_csv(file_path)#load dataset in dataframe
            if df.empty:
                raise ValueError("Dataset is empty.")
            logger.info("Dataset loaded successfully")
            logger.info(f"Dataset shape: {df.shape}")
            return df
        except Exception as e:
            logger.exception("Error occurred during data ingestion")
            raise ProjectException(f"Data ingestion failed: {e}") from e