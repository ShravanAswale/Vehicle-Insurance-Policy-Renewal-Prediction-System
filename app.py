# app.py – Streamlit dashboard for Vehicle Insurance Renewal Prediction

import os
import pandas as pd
import joblib
import streamlit as st

MODEL_PATH = "models/renewal_model_v3_xgb.pkl"
SCALER_PATH = "models/scaler_v3.pkl"
PREPROCESSED_PATH = "features/preprocessed.csv"


# ----------------------------
# Convert Yes/No → 1/0
# ----------------------------
def yes_no_convert(x):
    if isinstance(x, str):
        x = x.strip().lower()
        return 1 if x in ["yes", "y", "true", "1"] else 0
    return x


# ----------------------------
# Load model, scaler, column schema
# ----------------------------
@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

    df = pd.read_csv(PREPROCESSED_PATH)
    feature_cols = [c for c in df.columns if c != "Response"]

    return model, scaler, feature_cols


model, scaler, feature_cols = load_artifacts()

st.set_page_config(page_title="Vehicle Insurance Renewal", layout="wide")
st.title("🚗 Vehicle Insurance Renewal Prediction")


# ----------------------------
# Preprocess Input (MATCHES training exactly)
# ----------------------------
def preprocess_input(df):
    df = pd.get_dummies(df)
    df = df.reindex(columns=feature_cols, fill_value=0)
    scaled = scaler.transform(df)
    return pd.DataFrame(scaled, columns=feature_cols)


# Tabs
tab1, tab2 = st.tabs(["Single Prediction", "Batch Prediction"])


# ----------------------------
# SINGLE PREDICTION UI
# ----------------------------
with tab1:
    st.subheader("Enter Customer Details")

    c1, c2, c3 = st.columns(3)

    with c1:
        Gender = st.selectbox("Gender", ["Male", "Female"])
        Age = st.number_input("Age", 18, 100, 35)
        Driving_License = st.selectbox("Driving License", ["Yes", "No"])

    with c2:
        Region_Code = st.number_input("Region Code", 0.0, 60.0, 28.0)
        Previously_Insured = st.selectbox("Previously Insured", ["Yes", "No"])
        Vehicle_Age = st.selectbox("Vehicle Age", ["< 1 Year", "1-2 Year", "> 2 Years"])

    with c3:
        Vehicle_Damage = st.selectbox("Vehicle Damage", ["Yes", "No"])
        Annual_Premium = st.number_input("Annual Premium", 500.0, 300000.0, 25000.0)
        Policy_Sales_Channel = st.number_input("Policy Sales Channel", 0.0, 200.0, 26.0)
        Vintage = st.number_input("Vintage (days)", 0, 300, 150)


    if st.button("Predict"):
        record = {
            "Gender": Gender,
            "Age": Age,
            "Driving_License": yes_no_convert(Driving_License),
            "Region_Code": Region_Code,
            "Previously_Insured": yes_no_convert(Previously_Insured),
            "Vehicle_Age": Vehicle_Age,
            "Vehicle_Damage": yes_no_convert(Vehicle_Damage),
            "Annual_Premium": Annual_Premium,
            "Policy_Sales_Channel": Policy_Sales_Channel,
            "Vintage": Vintage
        }

        raw = pd.DataFrame([record])
        X = preprocess_input(raw)

        prob = float(model.predict_proba(X)[0][1])

        st.metric("Renewal Probability", f"{prob:.3f}")

        # ----------------------------
        # CUSTOM THRESHOLD
        # ----------------------------
        if prob >= 0.40:   # 40% threshold
            st.success("Customer is LIKELY to renew ✔ (prob ≥ 40%)")
        else:
            st.error("Customer is NOT likely to renew ❌ (prob < 40%)")

        st.write("Input Data")
        st.dataframe(raw)



# ----------------------------
# BATCH PREDICTION UI
# ----------------------------
with tab2:
    st.subheader("Upload CSV for Batch Prediction")

    file = st.file_uploader("Upload CSV", type=["csv"])

    if file:
        df = pd.read_csv(file)

        # Convert Yes/No text columns
        for col in ["Driving_License", "Previously_Insured", "Vehicle_Damage"]:
            if col in df.columns:
                df[col] = df[col].apply(yes_no_convert)

        X = preprocess_input(df)

        probs = model.predict_proba(X)[:, 1]
        preds = (probs >= 0.40).astype(int)   # use 40% threshold in batch too

        df_out = df.copy()
        df_out["Renewal Probability"] = probs
        df_out["Prediction"] = preds

        st.dataframe(df_out)

        st.download_button(
            "Download Predictions",
            df_out.to_csv(index=False).encode("utf-8"),
            file_name="renewal_predictions.csv"
        )
