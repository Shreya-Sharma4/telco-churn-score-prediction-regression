import matplotlib.pyplot as plt
import seaborn as sns
from ml.logger import logger

class EDA:
    #To get overview - shape, columns data types
    def dataset_overview(self, df):
        logger.info("Dataset overview started")
        print("\n--- Dataset Overview ---")
        print("Shape:", df.shape)
        print("\nColumns:")
        print(df.columns.tolist())
        print("\nData Types:")
        print(df.dtypes)
        logger.info(f"Dataset shape: {df.shape}")
        logger.info("Dataset overview completed")

    #To get how many missing values are present in each column
    def missing_values(self, df):
        logger.info("Missing values analysis started")
        print("\n--- Missing Values ---")
        missing = df.isnull().sum()
        print(missing[missing > 0])
        logger.info("Missing values analysis completed")

    #analysis of both numerical and categorical 
    def statistical_analysis(self, df):
        logger.info("Statistical analysis started")
        print("\n--- Statistical Analysis ---")
        print(df.describe(include="all"))
        logger.info("Statistical analysis completed")

    #To get the count of duplicate rows in the dataset
    def duplicate_analysis(self, df):
        logger.info("Duplicate analysis started")
        print("\n--- Duplicate Analysis ---")
        print("Duplicate rows:", df.duplicated().sum())
        logger.info(f"Duplicate rows: {df.duplicated().sum()}")
        logger.info("Duplicate analysis completed")

    #analysis of categorical columns
    def categorical_analysis(self, df):
        logger.info("Categorical analysis started")
        print("\n--- Categorical Columns ---")
        categorical_columns = df.select_dtypes(include=["object", "category"]).columns

        for column in categorical_columns:
            print(f"\n{column}:")
            print(df[column].value_counts(dropna=False))
        logger.info("Categorical analysis completed")


    #analysis of numerical columns
    def numerical_analysis(self, df):
        logger.info("Numerical analysis started")
        print("\n--- Numerical Columns ---")
        numerical_columns = df.select_dtypes(include="number").columns
        print(df[numerical_columns].describe())
        logger.info("Numerical analysis completed")

    selected_columns = ["Tenure Months","Monthly Charges","Churn Score","CLTV"]

    #tells us how strongly two numerical variables are related
    def correlation_analysis(self, df):
        logger.info("Correlation analysis started")
        print("\n--- Correlation Analysis ---")
        numerical_df = df.select_dtypes(include="number")
        correlation = numerical_df.corr()
        print(correlation)
        logger.info(f"\nCorrelation Matrix:\n{correlation}")
        logger.info("Correlation analysis completed")

    selected_columns = ["Tenure Months","Monthly Charges","Churn Score","CLTV"]

    #to visualize numerical data, A Histplot (Histogram) shows the distribution of a numerical feature.
    def plot_numerical_distributions(self, df):
        logger.info("Numerical distribution plots started")
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        axes = axes.flatten()
        for i, column in enumerate(self.selected_columns):
            sns.histplot(data=df, x=column, kde=True, ax=axes[i])
            axes[i].set_title(f"Distribution of {column}")
            axes[i].set_xlabel(column)
            axes[i].set_ylabel("Frequency")
        plt.tight_layout()
        plt.show()
        logger.info("Numerical distribution plots completed")

    #Shows the statistical spread, median, quartiles, and potential outliers by boxplot
    def plot_boxplots(self, df):
        logger.info("Boxplots started")
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        axes = axes.flatten()
        for i, column in enumerate(self.selected_columns):
            sns.boxplot(data=df, x=column, ax=axes[i])
            axes[i].set_title(f"Boxplot of {column}")
            axes[i].set_xlabel(column)
        plt.tight_layout()
        plt.show()
        logger.info("Boxplots completed")


    def plot_correlation_heatmap(self, df):
        logger.info("Correlation heatmap started")
        numerical_df = df.select_dtypes(include="number")
        correlation = numerical_df.corr()
        plt.figure(figsize=(14, 10))
        sns.heatmap(correlation,annot=True,cmap="coolwarm",fmt=".2f")
        plt.title("Correlation Heatmap")
        plt.show()
        logger.info("Correlation heatmap completed")
