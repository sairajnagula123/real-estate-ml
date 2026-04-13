import streamlit as st
import numpy as np
import pandas as pd
import joblib

# Load the trained model
model = joblib.load("real_estate_price_model.pkl")

st.set_page_config(page_title="🏡 Real Estate Price Prediction", layout="wide")

# App Title
st.title("🏠 Boston Real Estate Price Prediction")
st.write("Enter the property details below to estimate the house price (in $1000s).")

# Sidebar inputs
st.sidebar.header("Enter House Features")

# Input fields for all Boston Housing features
CRIM = st.sidebar.number_input("Per capita crime rate (CRIM)", min_value=0.0, step=0.1)
ZN = st.sidebar.number_input("Residential land zoned (ZN)", min_value=0.0, step=1.0)
INDUS = st.sidebar.number_input("Non-retail business acres (INDUS)", min_value=0.0, step=0.1)
CHAS = st.sidebar.selectbox("Tract bounds river (CHAS)", [0, 1])
NOX = st.sidebar.number_input("Nitric oxide concentration (NOX)", min_value=0.0, max_value=1.0, step=0.01)
RM = st.sidebar.number_input("Average number of rooms (RM)", min_value=1.0, step=0.1)
AGE = st.sidebar.number_input("Proportion of old units (AGE)", min_value=0.0, step=1.0)
DIS = st.sidebar.number_input("Distance to employment centers (DIS)", min_value=0.0, step=0.1)
RAD = st.sidebar.number_input("Accessibility to highways (RAD)", min_value=1, step=1)
TAX = st.sidebar.number_input("Property tax rate (TAX)", min_value=100, step=1)
PTRATIO = st.sidebar.number_input("Pupil–teacher ratio (PTRATIO)", min_value=10.0, step=0.1)
B = st.sidebar.number_input("Proportion of Black residents (B)", min_value=0.0, step=1.0)
LSTAT = st.sidebar.number_input("% Lower status population (LSTAT)", min_value=0.0, step=0.1)

# Create input array
input_data = np.array([[CRIM, ZN, INDUS, CHAS, NOX, RM, AGE, DIS, RAD, TAX, PTRATIO, B, LSTAT]])

# Predict button
if st.button("Predict House Price"):
    prediction = model.predict(input_data)[0]
    st.success(f"🏠 **Estimated House Price:** ${prediction * 1000:,.2f}")
    st.balloons()

# Footer
st.markdown("""
---
🧠 **About this project:**  
This app predicts the median value of houses in Boston using a Linear Regression model trained on the Boston Housing dataset.  
Model was trained after applying preprocessing steps like SimpleImputer and StandardScaler.
""")
