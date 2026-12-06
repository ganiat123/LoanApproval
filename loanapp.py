# -*- coding: utf-8 -*-
"""
BUS 458: Analytics - From Data to Decisions
Streamlit Interactive Deployment Template: Loan Approval Evaluation
"""

import streamlit as st
import pickle
import pandas as pd
import sklearn 

# ---------------------------------------------------------
# 1. PAGE CONFIGURATION & MODEL LOADING
# ---------------------------------------------------------
st.set_page_config(page_title="Loan Approval Decision", page_icon="🏦", layout="wide")

# Updated way to load for performance (Essential for GitHub/Streamlit Cloud deployment)
@st.cache_resource
def load_model():
    with open("my_model.pkl", "rb") as file:
        return pickle.load(file)

model = load_model()

st.title("Loan Approval Scoring Dashboard")
st.write("BUS 458 Interactive Decision Tool")
st.divider()

# ---------------------------------------------------------
# 2. INPUT FORM (3-COLUMN LAYOUT)
# ---------------------------------------------------------
st.subheader("Applicant Financial Profile")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("##### Loan Details")
    requested_loan = st.number_input("Requested Loan Amount ($)", min_value=1000,max_value=100000,value=10000,step=500)
    reason = st.selectbox("Reason for Loan", ["credit_card_refinancing", "home_improvement","debt_conslidation","major_purchase","other"])
    lender = st.selectbox("Lender",["A","B","C"])

with col2:
    st.markdown("##### Employment & Income")
    employment_status = st.selectbox("Employment Status",["full_time","part_time","unemployed"])
    employment_sector = st.selectbox("Employment Sector", ["communication_services","consumer_discretionary","consumer_staples","energy",
                                                           "financials","health_care","industrials","information_technology",
                                                           "materials","real_estate","utilities"])
    income = st.number_input("Monthly Gross Income ($)", min_value=0,max_value=50000,value=4000,step=100)
    housing = st.number_input("Monthly Housing Payment ($)",min_value=0,max_value=10000,value=1200,step=50)

with col3:
    st.markdown("##### Credit History")
    fico = st.slider("FICO Score",min_value=300,max_value=850,value=680,step=1)
    bankrupt = st.selectbox("Ever Bankrupt or Foreclosed?", ["No","Yes"])

# ---------------------------------------------------------
# 3. DATA PREPROCESSING
# ---------------------------------------------------------
# Assemble the live user inputs into a 1-row DataFrame
input_data = pd.DataFrame({
    "Requested_Loan_Amount":[requested_loan],
    "FICO_score":[fico],
    "Monthly_Gross_Income":[income],
    "Monthly_Housing_Payment":[housing],
    "Ever_Bankrupt_or_Foreclose":[1 if bankrupt == "Yes" else 0],
    "Reason":[reason],
    "Employment_Status":[employment_status],
    "Employment_Sector":[employment_sector],
    "Lender":[lender]
})

# One-hot encode categorical variables
input_data_encoded = pd.get_dummies(input_data, columns=["Reason", "Employment_Status","Employment_Sector","Lender"])

# Align columns to match the exact schema the model saw during training
model_columns = model.feature_names_in_
for col in model_columns:
    if col not in input_data_encoded.columns:
        input_data_encoded[col] = 0

# Reorder columns to match training order exactly
input_data_encoded = input_data_encoded[model_columns]
st.write(type(model))
st.write(input_data_encoded.T)

# ---------------------------------------------------------
# 4. PREDICTION & BUSINESS LOGIC
# ---------------------------------------------------------
st.divider()

if st.button("Evaluate Loan Application", type="primary", use_container_width=True):
    # Get both the 0/1 prediction AND the raw probability
    prediction = model.predict(input_data_encoded)[0]
    probabilities = model.predict_proba(input_data_encoded)[0]
    
    # probabilities[1] is the exact probability of a Bad Loan (Class 1)
    approval_prob = probabilities[1] 
    
    # Display the calculated risk percentage 
    st.write(f"**Calculated Approval Probability:** {approval_prob*100:.1f}%")
    
    # Apply business threshold logic (overriding the rigid 50% default)
    if approval_prob >= 0.15:
        st.success("The prediction is: **Approved** 💲")
    else:
        st.error("The prediction is: **Denied** 🚫 (Approval probability below 15%)")
