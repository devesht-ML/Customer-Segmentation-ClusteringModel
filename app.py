import streamlit as st
import joblib
from utils import predict_customer_segment

# Load models
scaler = joblib.load("model/scaler.pkl")
pca = joblib.load("model/pca.pkl")
kmeans = joblib.load("model/kmeans_model.pkl")

# Cluster meanings
cluster_info = {
    0: {
        "label": "Low Value / High Risk Customer",
        "reason": "Low spending, infrequent purchases, and long time since last purchase."
    },
    1: {
        "label": "Regular Customer",
        "reason": "Moderate purchase frequency and spending."
    },
    2: {
        "label": "High Value / Loyal Customer",
        "reason": "Frequent, recent purchases with high spending."
    }
}

st.title("Customer Segmentation Predictor")

recency = st.number_input("Recency (days)")
frequency = st.number_input("Frequency")
monetary = st.number_input("Monetary Value")

if st.button("Predict"):
    result = predict_customer_segment(
        recency, frequency, monetary,
        scaler, pca, kmeans, cluster_info
    )
    st.subheader("Raw Prediction Output (Debug)")
    st.write(result)
    st.subheader("Prediction Result")
    st.success(result["customer_type"])

    st.write(f"**Similarity Score:** {result['similarity_score']}%")
    st.progress(result["similarity_score"] / 100)

    st.markdown("### Why?")
    st.info(result["reason"])