
from setuptools import setup, find_packages

setup(
    name="telco-churn-score-prediction",
    version="1.0.0",
    author="Shreya Sharma",
    description="Telco Customer Churn Score Prediction using Machine Learning",
    packages=find_packages(),
    install_requires=[
        "numpy==2.5.5",
        "pandas==3.1.2",
        "matplotlib==3.11.2",
        "seaborn==0.13.2",
        "scikit-learn==1.10.0",
        "scipy==1.18.1",
        "Django==6.1.4",
        "xgboost==3.5.0",
    ],
)
