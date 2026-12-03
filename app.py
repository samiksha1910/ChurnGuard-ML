
from flask import Flask, render_template, request
import pandas as pd
import joblib
from pathlib import Path

app = Flask(__name__)

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "models" / "churnguard_model.pkl"
DATA_PATH = BASE_DIR / "data" / "raw" / "Telco-Customer-Churn.csv"

model = joblib.load(MODEL_PATH)

# Load and clean original dataset
df = pd.read_csv(DATA_PATH)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df = df.dropna().copy()

# Dashboard analytics
total_customers = len(df)
churned = int((df["Churn"] == "Yes").sum())
retained = total_customers - churned
churn_rate = round((churned / total_customers) * 100, 1)
monthly_revenue = round(df["MonthlyCharges"].sum(), 2)

# Churn by contract
contract_data = (
    df.groupby("Contract")["Churn"]
    .apply(lambda x: round((x == "Yes").mean() * 100, 1))
    .to_dict()
)

# Churn distribution
churn_distribution = {
    "Churned": churned,
    "Retained": retained
}


def get_recommendations(customer):
    recommendations = []

    if customer["Contract"] == "Month-to-month":
        recommendations.append(
            "Offer a discounted yearly contract to encourage long-term retention."
        )

    if customer["MonthlyCharges"] >= 80:
        recommendations.append(
            "Review the customer's plan and offer a suitable pricing option."
        )

    if customer["tenure"] <= 12:
        recommendations.append(
            "Provide onboarding support and an early loyalty benefit."
        )

    if customer["TechSupport"] == "No":
        recommendations.append(
            "Offer a technical support package to improve customer experience."
        )

    if customer["OnlineSecurity"] == "No":
        recommendations.append(
            "Recommend an online security add-on."
        )

    if not recommendations:
        recommendations.append(
            "Maintain regular engagement and monitor customer satisfaction."
        )

    return recommendations


@app.route("/")
def home():
    return render_template(
        "index.html",
        total_customers=total_customers,
        churned=churned,
        retained=retained,
        churn_rate=churn_rate,
        monthly_revenue=monthly_revenue,
        contract_data=contract_data,
        churn_distribution=churn_distribution
    )


@app.route("/predict", methods=["POST"])
def predict():
    try:
        customer = {
            "gender": request.form["gender"],
            "SeniorCitizen": int(request.form["SeniorCitizen"]),
            "Partner": request.form["Partner"],
            "Dependents": request.form["Dependents"],
            "tenure": int(request.form["tenure"]),
            "PhoneService": request.form["PhoneService"],
            "MultipleLines": request.form["MultipleLines"],
            "InternetService": request.form["InternetService"],
            "OnlineSecurity": request.form["OnlineSecurity"],
            "OnlineBackup": request.form["OnlineBackup"],
            "DeviceProtection": request.form["DeviceProtection"],
            "TechSupport": request.form["TechSupport"],
            "StreamingTV": request.form["StreamingTV"],
            "StreamingMovies": request.form["StreamingMovies"],
            "Contract": request.form["Contract"],
            "PaperlessBilling": request.form["PaperlessBilling"],
            "PaymentMethod": request.form["PaymentMethod"],
            "MonthlyCharges": float(request.form["MonthlyCharges"]),
            "TotalCharges": float(request.form["TotalCharges"])
        }

        input_df = pd.DataFrame([customer])

        prediction = int(model.predict(input_df)[0])
        probability = float(model.predict_proba(input_df)[0][1])

        if probability >= 0.60:
            risk_level = "High"
        elif probability >= 0.35:
            risk_level = "Medium"
        else:
            risk_level = "Low"

        recommendations = get_recommendations(customer)

        result = {
            "prediction": prediction,
            "probability": round(probability * 100, 2),
            "risk_level": risk_level,
            "recommendations": recommendations,
            "customer": customer
        }

        return render_template(
            "index.html",
            total_customers=total_customers,
            churned=churned,
            retained=retained,
            churn_rate=churn_rate,
            monthly_revenue=monthly_revenue,
            contract_data=contract_data,
            churn_distribution=churn_distribution,
            result=result
        )

    except Exception as e:
        return render_template(
            "index.html",
            total_customers=total_customers,
            churned=churned,
            retained=retained,
            churn_rate=churn_rate,
            monthly_revenue=monthly_revenue,
            contract_data=contract_data,
            churn_distribution=churn_distribution,
            error=str(e)
        )


if __name__ == "__main__":
    app.run(debug=True)
