import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

@st.cache_resource
def load_and_train():
    df = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')
    df.drop('customerID', axis=1, inplace=True)
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df.dropna(inplace=True)
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
    
    df_encoded = pd.get_dummies(df, drop_first=True)
    X = df_encoded.drop('Churn', axis=1)
    y = df_encoded['Churn']
    
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)
    return model, X.columns.tolist()

model, columns = load_and_train()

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
