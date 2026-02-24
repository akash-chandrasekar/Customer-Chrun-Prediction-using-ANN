
import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import pickle
import os

# Set page config
st.set_page_config(page_title="Customer Churn Prediction", layout="wide")

# Title and description
st.title("Customer Churn Prediction App")
st.markdown("Enter customer details below to predict the likelihood of churn.")

# Load model and scaler
@st.cache_resource
def load_resources():
    try:
        model_path = 'model.keras'
        scaler_path = 'scaler.pkl'
        
        if not os.path.exists(model_path):
            st.error(f"Model file not found at {model_path}. Please make sure 'model.keras' is in the same directory.")
            return None, None
            
        if not os.path.exists(scaler_path):
            st.error(f"Scaler file not found at {scaler_path}. Please make sure 'scaler.pkl' is in the same directory.")
            return None, None

        model = load_model(model_path)
        with open(scaler_path, 'rb') as f:
            scaler = pickle.load(f)
            
        return model, scaler
    except Exception as e:
        st.error(f"Error loading resources: {e}")
        return None, None

model, scaler = load_resources()

if model is not None and scaler is not None:
    # Input Form
    with st.form("churn_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            tenure = st.number_input("Tenure (months)", min_value=0, max_value=100, value=12)
            monthly_charges = st.number_input("Monthly Charges", min_value=0.0, value=50.0)
            total_charges = st.number_input("Total Charges", min_value=0.0, value=600.0)
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            
        with col2:
            payment_method = st.selectbox("Payment Method", ["Cash", "Credit", "Debit", "UPI"])
            internet_service = st.selectbox("Internet Service", ["DSL", "Fiber", "No"])
            tech_support = st.selectbox("Tech Support", ["No", "Yes"])
            online_security = st.selectbox("Online Security", ["No", "Yes"])
            support_calls = st.number_input("Support Calls", min_value=0, max_value=20, value=0)

        submitted = st.form_submit_button("Predict Churn")

    if submitted:
        # Preprocessing
        # 1. Initialize dataframe with all encoded columns set to 0
        # Columns based on get_features.py analysis:
        # ['tenure', 'monthly_charges', 'total_charges', 'tech_support', 'online_security', 'support_calls', 
        #  'contract_One year', 'contract_Two year', 'payment_method_Credit', 'payment_method_Debit', 'payment_method_UPI', 
        #  'internet_service_Fiber']
        
        feature_cols = [
            'tenure', 'monthly_charges', 'total_charges', 
            'tech_support', 'online_security', 'support_calls', 
            'contract_One year', 'contract_Two year', 
            'payment_method_Credit', 'payment_method_Debit', 'payment_method_UPI', 
            'internet_service_Fiber'
        ]
        
        input_data = pd.DataFrame(0, index=[0], columns=feature_cols)
        
        # 2. Map Inputs
        input_data['tenure'] = tenure
        input_data['monthly_charges'] = monthly_charges
        input_data['total_charges'] = total_charges
        input_data['support_calls'] = support_calls
        
        # Map Binary
        input_data['tech_support'] = 1 if tech_support == 'Yes' else 0
        input_data['online_security'] = 1 if online_security == 'Yes' else 0
        
        # Map One-Hot Encoded
        if contract == 'One year':
            input_data['contract_One year'] = 1
        elif contract == 'Two year':
            input_data['contract_Two year'] = 1
            
        if payment_method == 'Credit':
            input_data['payment_method_Credit'] = 1
        elif payment_method == 'Debit':
            input_data['payment_method_Debit'] = 1
        elif payment_method == 'UPI':
            input_data['payment_method_UPI'] = 1
            
        if internet_service == 'Fiber':
            input_data['internet_service_Fiber'] = 1
            
        # 3. Scale numerical features
        cols_to_scale = ['tenure', 'monthly_charges', 'total_charges']
        input_data[cols_to_scale] = scaler.transform(input_data[cols_to_scale])
        
        # Predict
        try:
            prediction = model.predict(input_data)
            churn_prob = prediction[0][0]
            
            st.subheader("Prediction Result")
            
            if churn_prob > 0.5:
                st.error(f"Churn Predicted (Probability: {churn_prob:.2f})")
                st.write("This customer is likely to churn.")
            else:
                st.success(f"No Churn Predicted (Probability: {churn_prob:.2f})")
                st.write("This customer is likely to stay.")
                
        except Exception as e:
            st.error(f"Error making prediction: {e}")

