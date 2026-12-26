# Telco Customer Churn Score Prediction

## Overview
A Machine Learning regression project that predicts customer Churn Scores using the IBM Telco Customer Churn dataset.

## Objective
To predict the vendor-provided Churn Score based on customer demographics, subscribed services, account information, and Customer Lifetime Value (CLTV).

**Note:** This project predicts the existing Churn Score, not actual customer churn probability.

## Technologies Used
- Python
- Django
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn

## Project Structure
- `data/` – Raw and processed datasets
- `ml/data_ingestion/` – Dataset loading
- `ml/eda/` – Exploratory Data Analysis
- `ml/preprocessing/` – Data cleaning and feature engineering
- `ml/training/` – Train-test splitting and model training
- `predictor/` – Django application
- `regression/` – Django project configuration

## Current Progress
- Data ingestion
- Exploratory Data Analysis
- Data type conversion and missing value handling
- Irrelevant column removal
- Feature and target separation
- Train-test splitting
- Categorical encoding using OneHotEncoder
- Numerical scaling using StandardScaler
- Logging and custom exception handling

## Future Work
- Train and compare regression algorithms
- Perform cross-validation
- Evaluate model performance
- Select and save the best model
- Integrate the trained model with Django
- Build a prediction interface

## Installation

```bash
git clone <repository-url>
cd regression
pip install -r requirements.txt
python main.py
```

## Dataset
IBM Telco Customer Churn dataset.

## Author
Shreya Sharma