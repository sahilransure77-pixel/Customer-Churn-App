import streamlit as st
import pandas as pd
import joblib

model = joblib.load('churn_model.pkl')
columns = joblib.load('model_columns.pkl')

st.title("📊 Customer Churn Prediction App")
st.write("Enter customer details below to predict whether they will leave or stay:")

tenure = st.slider("Tenure (Months with the company)", 0, 72, 12)
monthly_charges = st.number_input("Monthly Charges ($)", 10.0, 150.0, 70.0)
total_charges = st.number_input("Total Charges ($)", 10.0, 9000.0, 840.0)
contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])

if st.button("Predict Churn"):
    input_data = pd.DataFrame(0, index=[0], columns=columns)
    
    input_data['tenure'] = tenure
    input_data['MonthlyCharges'] = monthly_charges
    input_data['TotalCharges'] = total_charges
    
    if contract == "One year" and 'Contract_One year' in columns:
        input_data['Contract_One year'] = 1
    elif contract == "Two year" and 'Contract_Two year' in columns:
        input_data['Contract_Two year'] = 1
        
    if internet_service == "Fiber optic" and 'InternetService_Fiber optic' in columns:
        input_data['InternetService_Fiber optic'] = 1
    elif internet_service == "No" and 'InternetService_No' in columns:
        input_data['InternetService_No'] = 1

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1] * 100

    if prediction == 1:
        st.error(f"⚠️ High Risk! This customer has a {probability:.1f}% chance of leaving (Churn).")
    else:
        st.success(f"✅ Low Risk! This customer has a {100 - probability:.1f}% chance of staying.")
