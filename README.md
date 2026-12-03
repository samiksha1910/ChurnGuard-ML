# ChurnGuard AI

An AI-powered customer churn prediction system built using Machine Learning.

## Project Overview
ChurnGuard AI predicts whether a telecom customer is likely to leave a service. It uses a Logistic Regression model trained on the IBM Telco Customer Churn dataset.

## Features
- Customer churn prediction
- Churn probability score
- Low, Medium, and High risk classification
- Customer retention recommendations
- Dashboard with churn statistics and visualizations

## Machine Learning
- Algorithm: Logistic Regression
- Dataset: IBM Telco Customer Churn
- Accuracy: 80.38%
- Precision: 64.85%
- Recall: 57.22%
- F1 Score: 60.80%

## Tech Stack
- Python
- Flask
- Pandas
- NumPy
- Scikit-learn
- Joblib
- HTML, CSS, JavaScript
- Chart.js

ChurnGuard-ML/
|-- app.py
|-- data/
|   |-- raw/
|-- models/
|   |-- churnguard_model.pkl
|-- static/
|   |-- css/
|-- templates/
|-- requirements.txt
|-- README.md```

## Run Locally

1. Clone the repository:
   ```bash
   git clone YOUR_REPOSITORY_URL
   ```
2. Navigate into the project:
   ```bash
   cd ChurnGuard-ML
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Start the application:
   ```bash
   python app.py
   ```
5. Open http://127.0.0.1:5000 in your browser.

## Future Improvements
- Improve model performance
- Add more machine learning models
- Deploy the application online