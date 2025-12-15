
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

st.set_page_config(page_title="Telco Churn Prediction", layout="wide")
st.title("Telco Customer Churn Prediction")
st.caption("Model: RandomForest (Ensemble). Bukan KNN dan bukan DT tunggal.")

model = joblib.load("churn_rf_pipeline.joblib")
cat_uniques = joblib.load("cat_uniques.joblib")
df = pd.read_csv("telco_clean.csv")

tabs = st.tabs(["EDA", "Prediksi"])

# ======================
# TAB EDA (visualisasi)
# ======================
with tabs[0]:
    st.subheader("Visualisasi Dataset")

    col1, col2 = st.columns(2)

    with col1:
        counts = df["Churn"].value_counts().sort_index()
        fig = plt.figure()
        plt.bar(["No (0)", "Yes (1)"], counts.values)
        plt.title("Distribusi Churn")
        plt.ylabel("Jumlah")
        st.pyplot(fig)

    with col2:
        if "tenure" in df.columns:
            mean_tenure = df.groupby("Churn")["tenure"].mean()
            fig = plt.figure()
            plt.bar(["No (0)", "Yes (1)"], mean_tenure.values)
            plt.title("Rata-rata Tenure per Churn")
            plt.ylabel("Rata-rata tenure")
            st.pyplot(fig)
        else:
            st.info("Kolom tenure tidak ditemukan.")

    if "MonthlyCharges" in df.columns:
        fig = plt.figure()
        data0 = df[df["Churn"] == 0]["MonthlyCharges"]
        data1 = df[df["Churn"] == 1]["MonthlyCharges"]
        plt.hist(data0, bins=30, alpha=0.6, label="No Churn (0)")
        plt.hist(data1, bins=30, alpha=0.6, label="Churn (1)")
        plt.title("MonthlyCharges Distribution")
        plt.xlabel("MonthlyCharges")
        plt.ylabel("Frekuensi")
        plt.legend()
        st.pyplot(fig)

    st.write("Preview data")
    st.dataframe(df.head(), use_container_width=True)

# ======================
# TAB Prediksi
# ======================
with tabs[1]:
    st.subheader("Prediksi Churn (Input Manual)")

    # pisahkan fitur input dari target
    feature_cols = [c for c in df.columns if c != "Churn"]

    with st.sidebar:
        st.header("Input Customer")
        inputs = {}

        for c in feature_cols:
            if c in cat_uniques:
                opts = [""] + cat_uniques[c]
                inputs[c] = st.selectbox(c, opts, index=0)
            else:
                inputs[c] = st.text_input(c, value="")

        threshold = st.slider("Threshold", 0.1, 0.9, 0.5, 0.05)
        btn = st.button("Predict")

    if btn:
        X_input = pd.DataFrame([inputs])

        # cast numeric
        for col in X_input.columns:
            if col not in cat_uniques:
                X_input[col] = pd.to_numeric(X_input[col], errors="coerce")

        proba = float(model.predict_proba(X_input)[:, 1][0])
        pred = 1 if proba >= threshold else 0

        st.write("Probabilitas Churn:", proba)
        st.write("Prediksi:", "CHURN (1)" if pred == 1 else "TIDAK CHURN (0)")

        fig = plt.figure()
        plt.bar(["Prob Churn", "Prob Not Churn"], [proba, 1 - proba])
        plt.ylim(0, 1)
        plt.title("Prediction Probability")
        st.pyplot(fig)
