# Traffic Accident Severity Prediction Using Machine Learning and Explainable AI

## Overview

Traffic Accident Severity Prediction is a machine learning project designed to predict the severity of road traffic accidents using accident-related data.

The project uses machine learning classification algorithms to analyze accident characteristics and predict severity levels. Explainable AI techniques, particularly SHAP (SHapley Additive exPlanations), are used to understand the contribution of individual features to model predictions.

The system also includes a Flask-based web application for interacting with the trained model and viewing prediction results.

## Objectives

- Predict traffic accident severity using machine learning.
- Analyze accident-related features and their influence on predictions.
- Compare Random Forest and XGBoost classification models.
- Apply SHAP for model explainability.
- Provide a web interface for accident severity prediction.

## Dataset

The dataset contains **100,927 accident records** with 44 original attributes.

### Dataset Details

| Description | Value |
|---|---|
| Total records | 100,927 |
| Original attributes | 44 |
| Target variable | `collision_severity` |
| Number of classes | 3 |
| Missing values after cleaning | 0 |
| Duplicate records after cleaning | 0 |

### Target Class Distribution

| Severity Class | Number of Records |
|---|---:|
| Class 1 | 1,502 |
| Class 2 | 23,567 |
| Class 3 | 75,858 |

The dataset is imbalanced, with Class 3 representing the majority of records. Therefore, model evaluation considers classification metrics beyond accuracy.

## Technologies Used

- **Programming Language:** Python
- **Machine Learning:** Scikit-learn, XGBoost
- **Explainable AI:** SHAP
- **Backend:** Flask
- **Database:** MySQL
- **Frontend:** HTML, CSS, JavaScript
- **Data Processing:** Pandas, NumPy
- **Model Serialization:** Joblib

## Machine Learning Models

### Random Forest

Random Forest is used as a baseline classification model. It combines multiple decision trees to predict accident severity.

### XGBoost

XGBoost is used as a gradient-boosting classification model. It builds an ensemble of decision trees sequentially to improve predictive performance.

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix

Because the dataset is imbalanced, macro-F1 and class-wise performance are important for evaluating the model.

## Explainable AI Using SHAP

SHAP is used to interpret the predictions made by the trained machine learning model.

The explainability component includes:

- **Global Feature Importance:** Identifies features that contribute most to model predictions.
- **SHAP Summary Plot:** Shows the overall contribution and direction of feature effects.
- **Local SHAP Explanation:** Explains how individual features contribute to a specific prediction.

SHAP values explain the model's predictive behavior and should not be interpreted as proof of causal relationships.

## System Architecture

The project follows a machine learning pipeline:

1. Data collection and loading
2. Data cleaning and preprocessing
3. Feature engineering
4. Categorical feature encoding
5. Model training
6. Model evaluation
7. SHAP-based model explanation
8. Flask-based prediction application

## Project Structure

```text
Traffic_Accident_Prediction/
│
├── backend/
│   ├── app.py
│   ├── config.py
│   ├── database/
│   │   ├── connection.py
│   │   ├── models.py
│   │   └── queries.py
│   ├── routes/
│   │   ├── auth.py
│   │   ├── dashboard.py
│   │   ├── history.py
│   │   └── prediction.py
│   └── services/
│       ├── explanation.py
│       ├── prediction.py
│       └── risk.py
│
├── data/
│   ├── raw/
│   │   └── accidents.csv
│   └── processed/
│       └── cleaned_accidents.csv
│
├── deployment/
├── docs/
├── frontend/
├── models/
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Muthusamy733/Traffic-Accident-Severity-Prediction.git
```

Navigate to the project directory:

```bash
cd Traffic-Accident-Severity-Prediction
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the virtual environment.

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 3. Install Dependencies

If a `requirements.txt` file is available:

```bash
pip install -r requirements.txt
```

Otherwise, install the required packages:

```bash
pip install flask pandas numpy scikit-learn xgboost shap joblib mysql-connector-python
```

### 4. Configure the Database

Configure the MySQL database connection using the project's configuration file.

Update the database name, username, password, and host according to your local environment.

Do not upload database passwords or secret configuration values to GitHub.

### 5. Run the Application

From the project root directory:

```bash
python backend/app.py
```

Open the local application URL shown in the terminal.

## Application Features

- Accident severity prediction
- Machine learning-based classification
- Prediction result visualization
- SHAP-based prediction explanation
- User authentication
- Prediction history
- Dashboard and risk-related information

*Only features implemented and tested in the current repository should be considered available.*

## Future Enhancements

- Improve minority-class prediction performance.
- Evaluate additional machine learning algorithms.
- Perform external validation using independent accident datasets.
- Improve prediction reliability through probability calibration.
- Enhance the user interface and visualization.
- Investigate potential data leakage from features recorded after an accident.

## Disclaimer

This project is developed for academic and research purposes. The predictions are based on patterns learned from historical accident data and should not be treated as guaranteed outcomes or as a substitute for professional road-safety analysis.

Feature importance and SHAP explanations describe model behavior and do not establish causal relationships.

## Author

**Muthusamy R**

B.Tech Information Technology

GitHub: [Muthusamy733](https://github.com/Muthusamy733)

