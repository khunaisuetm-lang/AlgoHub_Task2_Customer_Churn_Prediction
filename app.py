import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="Customer Churn Prediction", page_icon="📉", layout="centered")

# ---------- Load model artifacts ----------
@st.cache_resource
def load_artifacts():
    model = joblib.load("model.pkl")
    scaler = joblib.load("scaler.pkl")
    label_encoders = joblib.load("label_encoders.pkl")
    metadata = joblib.load("metadata.pkl")
    return model, scaler, label_encoders, metadata

model, scaler, label_encoders, metadata = load_artifacts()
feature_cols = metadata["feature_cols"]
categorical_cols = metadata["categorical_cols"]
numeric_cols = metadata["numeric_cols"]

st.title("📉 Customer Churn Prediction")
st.markdown(
    "**Week 3 — Customer Churn Prediction.** Enter a customer's details below "
    "and the model will predict whether they are likely to churn."
)

with st.expander("ℹ️ About this model"):
    m = metadata["metrics"]
    st.write(f"**Model:** {metadata['best_model_name']}")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Accuracy", f"{m['accuracy']*100:.1f}%")
    c2.metric("Precision", f"{m['precision']*100:.1f}%")
    c3.metric("Recall", f"{m['recall']*100:.1f}%")
    c4.metric("F1 Score", f"{m['f1']*100:.1f}%")
    c5.metric("ROC AUC", f"{m['roc_auc']:.3f}")
    st.caption("Trained on the IBM Telco Customer Churn dataset (7,043 customers).")

st.divider()

# ---------- Input form ----------
st.subheader("Customer Details")

col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ["Female", "Male"])
    senior = st.selectbox("Senior Citizen", ["No", "Yes"])
    partner = st.selectbox("Has Partner", ["No", "Yes"])
    dependents = st.selectbox("Has Dependents", ["No", "Yes"])
    tenure = st.slider("Tenure (months)", 0, 72, 12)
    phone_service = st.selectbox("Phone Service", ["No", "Yes"])
    multiple_lines = st.selectbox("Multiple Lines", ["No phone service", "No", "Yes"])
    internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    online_security = st.selectbox("Online Security", ["No internet service", "No", "Yes"])
    online_backup = st.selectbox("Online Backup", ["No internet service", "No", "Yes"])

with col2:
    device_protection = st.selectbox("Device Protection", ["No internet service", "No", "Yes"])
    tech_support = st.selectbox("Tech Support", ["No internet service", "No", "Yes"])
    streaming_tv = st.selectbox("Streaming TV", ["No internet service", "No", "Yes"])
    streaming_movies = st.selectbox("Streaming Movies", ["No internet service", "No", "Yes"])
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    paperless_billing = st.selectbox("Paperless Billing", ["No", "Yes"])
    payment_method = st.selectbox(
        "Payment Method",
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
    )
    monthly_charges = st.number_input("Monthly Charges ($)", 0.0, 500.0, 70.0, step=0.5)
    total_charges = st.number_input("Total Charges ($)", 0.0, 10000.0, float(70.0 * tenure), step=1.0)

st.divider()

if st.button("🔮 Predict Churn", use_container_width=True, type="primary"):
    raw_input = {
        "gender": gender,
        "SeniorCitizen": 1 if senior == "Yes" else 0,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
    }

    input_df = pd.DataFrame([raw_input])

    # Encode categoricals using the saved label encoders
    for col in categorical_cols:
        le = label_encoders[col]
        val = input_df.at[0, col]
        if val in le.classes_:
            input_df[col] = le.transform([val])
        else:
            input_df[col] = 0  # fallback for unseen category

    input_df = input_df[feature_cols]

    # Scale numeric columns
    input_scaled = input_df.copy()
    input_scaled[numeric_cols] = scaler.transform(input_df[numeric_cols])

    pred = model.predict(input_scaled)[0]
    proba = model.predict_proba(input_scaled)[0][1]

    st.subheader("Result")
    if pred == 1:
        st.error(f"⚠️ This customer is **likely to churn** — churn probability: **{proba*100:.1f}%**")
    else:
        st.success(f"✅ This customer is **likely to stay** — churn probability: **{proba*100:.1f}%**")

    st.progress(min(max(proba, 0.0), 1.0))

    with st.expander("See input summary"):
        st.dataframe(pd.DataFrame([raw_input]).T.rename(columns={0: "Value"}))

st.divider()
st.caption("Built with Streamlit • Model: Logistic Regression / Random Forest • Dataset: IBM Telco Customer Churn")
