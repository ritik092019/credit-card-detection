import streamlit as st
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# ------------------------------
# PAGE CONFIG
# ------------------------------
st.set_page_config(page_title="Fraud Detection Dashboard", layout="wide")

# ------------------------------
# CUSTOM CSS
# ------------------------------
st.markdown("""
<style>
body {
    background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
}
.card {
    background: rgba(255,255,255,0.08);
    padding: 20px;
    border-radius: 15px;
    backdrop-filter: blur(8px);
    text-align: center;
}
.title {
    font-size: 36px;
    color: white;
    text-align: center;
}
.metric {
    font-size: 22px;
    color: #00ffcc;
}
</style>
""", unsafe_allow_html=True)

# ------------------------------
# LOAD MODEL
# ------------------------------
model = joblib.load("../models/fraud_model.pkl")
scaler = joblib.load("../models/scaler.pkl")

# ------------------------------
# SIDEBAR
# ------------------------------
st.sidebar.title("⚙️ Controls")
option = st.sidebar.radio("Choose Mode", ["Single Prediction", "Bulk CSV Upload"])

# ------------------------------
# HEADER
# ------------------------------
st.markdown('<div class="title">💳 Fraud Detection Dashboard</div>', unsafe_allow_html=True)
st.markdown("---")

# =========================================================
# 🔹 MODE 1: SINGLE PREDICTION
# =========================================================
if option == "Single Prediction":

    col1, col2, col3 = st.columns(3)

    with col1:
        amount = st.number_input("💰 Amount", min_value=0.0)

    with col2:
        time = st.number_input("⏱ Time", min_value=0.0)

    with col3:
        risk_level = st.selectbox("⚠️ Risk Level", ["Low", "Medium", "High"])

    # ------------------------------
    # FEATURE GENERATION
    # ------------------------------
    if risk_level == "Low":
        features = np.random.normal(0, 1, (1, 28))
    elif risk_level == "Medium":
        features = np.random.normal(2, 2, (1, 28))
    else:
        features = np.random.normal(6, 3, (1, 28))  # fraud-like

    input_data = np.concatenate([[time], features.flatten(), [amount]]).reshape(1, -1)

    # ------------------------------
    # ANALYZE BUTTON
    # ------------------------------
    if st.button("🔍 Analyze Transaction"):

        input_scaled = scaler.transform(input_data)

        # Probability-based prediction
        prob = model.predict_proba(input_scaled)[0][1]

        threshold = 0.3
        pred = 1 if prob > threshold else 0

        colA, colB = st.columns(2)

        with colA:
            if pred == 0:
                st.success("✅ SAFE TRANSACTION")
            else:
                st.error("❌ FRAUD DETECTED")

        with colB:
            st.metric("Fraud Probability", f"{prob*100:.2f}%")

    # ------------------------------
    # REAL FRAUD TEST BUTTON
    # ------------------------------
    st.markdown("---")

    if st.button("📂 Load Real Fraud Example"):

        df = pd.read_csv("../data/creditcard.csv")

        fraud_row = df[df["Class"] == 1].sample(1)

        X = fraud_row.drop("Class", axis=1)

        scaled = scaler.transform(X)

        prob = model.predict_proba(scaled)[0][1]

        st.error(f"❌ REAL FRAUD DETECTED ({prob*100:.2f}%)")

        st.write("📄 Fraud Sample Data:")
        st.dataframe(fraud_row)

# =========================================================
# 🔹 MODE 2: BULK CSV UPLOAD
# =========================================================
elif option == "Bulk CSV Upload":

    uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)

        st.write("📄 Uploaded Data:")
        st.dataframe(df.head())

        if st.button("Analyze File"):

            X = df.drop('Class', axis=1, errors='ignore')

            X_scaled = scaler.transform(X)

            probs = model.predict_proba(X_scaled)[:, 1]

            df['Fraud_Probability'] = probs
            df['Prediction'] = (probs > 0.3).astype(int)

            st.success("✅ Analysis Complete!")
            st.dataframe(df.head())

            # Chart
            counts = df['Prediction'].value_counts()

            fig, ax = plt.subplots()
            ax.bar(["Normal", "Fraud"], counts)
            ax.set_title("Prediction Distribution")
            st.pyplot(fig)

# =========================================================
# 🔹 SIDEBAR FRAUD TEST BUTTON
# =========================================================
if st.sidebar.button("⚠️ Test Fraud Case"):
    fake_input = np.random.normal(8, 3, (1, 30))
    fake_scaled = scaler.transform(fake_input)

    prob = model.predict_proba(fake_scaled)[0][1]

    if prob > 0.3:
        st.sidebar.error(f"❌ Fraud Detected ({prob*100:.2f}%)")
    else:
        st.sidebar.warning(f"Still Normal ({prob*100:.2f}%)")

# =========================================================
# DASHBOARD METRICS
# =========================================================
st.markdown("---")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown('<div class="card"><h3>Total Features</h3><p class="metric">30</p></div>', unsafe_allow_html=True)

with col2:
    st.markdown('<div class="card"><h3>Model Used</h3><p class="metric">Logistic Regression</p></div>', unsafe_allow_html=True)

with col3:
    st.markdown('<div class="card"><h3>Status</h3><p class="metric">Active</p></div>', unsafe_allow_html=True)

# ------------------------------
# FOOTER
# ------------------------------
st.markdown("---")
st.markdown("<center style='color:gray;'>Developed by Ritik Asthana 🚀</center>", unsafe_allow_html=True)