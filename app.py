import streamlit as st
import numpy as np
import joblib

model = joblib.load('fraud_model.pkl')
le = joblib.load('label_encoder.pkl')

st.title("UPI Fraud Detection System")
st.write("Enter the transaction details to check whether the transaction is Safe or Fraud.")

trans_type = st.selectbox("Transaction Type", list(le.classes_))
amount = st.number_input("Transaction Amount", value=5000.0)
oldbalanceOrg = st.number_input("Sender Old Balance", value=10000.0)
newbalanceOrig = st.number_input("Sender New Balance", value=5000.0)
oldbalanceDest = st.number_input("Receiver Old Balance", value=0.0)
newbalanceDest = st.number_input("Receiver New Balance", value=5000.0)

if st.button("Check Transaction"):
    type_encoded = le.transform([trans_type])[0]
    input_data = np.array([[type_encoded, amount, oldbalanceOrg, newbalanceOrig, oldbalanceDest, newbalanceDest]])
    prediction = model.predict(input_data)[0]

    if prediction == 1:
        st.error("🚨 ALERT: This is a FRAUD Transaction!")
    else:
        st.success("✅ SAFE: This is a Normal (Legitimate) Transaction.")
