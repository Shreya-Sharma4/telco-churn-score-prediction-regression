# Telco Customer Churn Score Prediction

## Project Overview
A machine learning regression project that predicts customer Churn Scores using customer information, service subscriptions, and account details.

The project trains and compares five regression algorithms and provides a Django-based web interface for making predictions.

## Dataset
IBM Extended Telco Customer Churn Dataset.

- Total records: 7,043
- Target variable: `Churn Score`
- Features: 20

## Machine Learning Algorithms
1. Linear Regression
2. Decision Tree Regression
3. Random Forest Regression
4. Support Vector Regression (SVR)
5. XGBoost Regression

## Project Workflow
1. Data ingestion
2. Exploratory Data Analysis (EDA)
3. Data cleaning and preprocessing
4. Feature engineering
5. Train-test split
6. Cross-validation
7. Model training
8. Model evaluation and comparison
9. Model serialization using Joblib
10. Customer score prediction through Django

## Evaluation Metrics
- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- R² Score

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- Django
- Joblib

## Project Structure
```text
regression/
├── data/
├── logs/
├── ml/
│   ├── data_ingestion/
│   ├── eda/
│   ├── preprocessing/
│   ├── training/
│   ├── evaluation/
│   ├── predict.py
│   ├── logger.py
│   └── exceptions.py
├── models/
├── predictor/
├── regression/
├── main.py
├── manage.py
├── requirements.txt
├── setup.py
└── README.md
```

## Installation and Execution

### 1. Clone the repository
```bash
git clone https://github.com/Shreya-Sharma4/telco-churn-score-prediction-regression.git
cd regression
```

### 2. Create a virtual environment
```bash
python -m venv venv
```

### 3. Activate the environment (Windows)
```bash
venv\Scripts\activate
```

### 4. Install dependencies
```bash
pip install -r requirements.txt
pip install -e .
```

### 5. Train models and generate artifacts
```bash
python main.py
```

### 6. Start Django
```bash
python manage.py runserver
```

Open `http://127.0.0.1:8000/` in your browser.

## Note
This project predicts the dataset's existing Churn Score. It does not directly predict actual churn probability. Model performance is evaluated using regression metrics.
