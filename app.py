import streamlit as st
import joblib
import numpy as np
from tensorflow import keras

# โหลดโมเดล
ml_model = joblib.load("models/ml_model.pkl")
nn_model = keras.models.load_model("models/nn_model.h5", compile=False)

st.title("Student Score Prediction")

# เมนูเลือกหน้า
page = st.sidebar.selectbox(
    "Choose Model",
    ["Machine Learning Model", "Neural Network Model"]
)

# ---------------- ML PAGE ----------------
if page == "Machine Learning Model":

    st.header("Machine Learning Prediction")

    study = st.number_input("Study Hours per week")
    attendance = st.number_input("Attendance %")
    sleep = st.number_input("Sleep Hours per day")
    grade = st.number_input("Previous Grade (0-3)")

    if st.button("Predict ML"):

        X = np.array([[study, attendance, sleep, grade]])
        pred = ml_model.predict(X)

        st.success(f"Predicted Score (ML): {pred[0]:.2f}")


# ---------------- NN PAGE ----------------
if page == "Neural Network Model":

    st.header("Neural Network Prediction")

    study = st.number_input("Study Hours per week (NN)")
    attendance = st.number_input("Attendance % (NN)")
    sleep = st.number_input("Sleep Hours per day (NN)")
    grade = st.number_input("Previous Grade (0-3) (NN)")

    if st.button("Predict NN"):

        X = np.array([[study, attendance, sleep, grade]])
        pred = nn_model.predict(X)

        st.success(f"Predicted Score (NN): {pred[0][0]:.2f}")