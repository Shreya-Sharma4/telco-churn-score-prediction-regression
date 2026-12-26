from setuptools import setup, find_packages

setup(
    name="telco-churn-score-prediction",
    version="1.0.0",
    author="Shreya Sharma",
    description="Telco Customer Churn Score Prediction using Machine Learning",
    packages=find_packages(),
    install_requires=[
        "numpy",
        "pandas",
        "scikit-learn",
        "matplotlib",
        "seaborn",
        "scipy",
        "Django",
        "xgboost",
    ]
)