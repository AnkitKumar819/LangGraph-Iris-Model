import streamlit as st
import pandas as pd
import joblib

# ===== Load Model =====
@st.cache_resource
def load_model():
    return joblib.load("Iris.pkl")  # Ensure Iris.pkl is in the same folder

# ===== Label mapping (numeric → species name) =====
label_map = {
    0: "Iris-setosa",
    1: "Iris-versicolor",
    2: "Iris-virginica"
}

model = load_model()

# ===== App Title =====
st.title("🌸 Iris Flower Species Predictor")
st.write("Enter the sepal and petal measurements to predict the Iris species.")

# ===== User Inputs =====
sepal_length = st.number_input("Sepal Length (cm)", min_value=0.0, max_value=10.0, value=5.1)
sepal_width = st.number_input("Sepal Width (cm)", min_value=0.0, max_value=10.0, value=3.5)
petal_length = st.number_input("Petal Length (cm)", min_value=0.0, max_value=10.0, value=1.4)
petal_width = st.number_input("Petal Width (cm)", min_value=0.0, max_value=10.0, value=0.2)

# ===== Predict Button =====
if st.button("Predict"):
    # Match training column names
    feature_names = ['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm']
    input_df = pd.DataFrame([[sepal_length, sepal_width, petal_length, petal_width]],
                            columns=feature_names)
    
    prediction_code = model.predict(input_df)[0]
    prediction_name = label_map.get(prediction_code, str(prediction_code))
    
    st.success(f"🌼 Predicted Species: **{prediction_name}**")
