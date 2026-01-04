import streamlit as st
import numpy as np
import pandas as pd
import joblib
import os

from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
streamlit run app.py
streamlit run app.py --server.address localhost --server.port 8501
# -----------------------------------
# Train & Save Model (only once)
# -----------------------------------
MODEL_FILE = "iris_rf_model.pkl"

def train_and_save_model():
    iris = load_iris()
    X = iris.data
    y = iris.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
    model.fit(X_train, y_train)

    joblib.dump(model, MODEL_FILE)

# Train model if it does not exist
if not os.path.exists(MODEL_FILE):
    train_and_save_model()

# Load trained model
model = joblib.load(MODEL_FILE)

# -----------------------------------
# Streamlit UI
# -----------------------------------
st.set_page_config(page_title="Iris Flower Predictor", layout="centered")

st.title("🌸 Iris Flower Prediction App")
st.write("Predict the **Iris flower species** using a Random Forest model.")

# Sidebar inputs
st.sidebar.header("Input Features")

sepal_length = st.sidebar.slider("Sepal Length (cm)", 4.0, 8.0, 5.8)
sepal_width  = st.sidebar.slider("Sepal Width (cm)", 2.0, 4.5, 3.0)
petal_length = st.sidebar.slider("Petal Length (cm)", 1.0, 7.0, 4.0)
petal_width  = st.sidebar.slider("Petal Width (cm)", 0.1, 2.5, 1.2)

input_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])

# Predict
if st.button("Predict"):
    prediction = model.predict(input_data)
    prediction_proba = model.predict_proba(input_data)

    species = ["Setosa", "Versicolor", "Virginica"]

    st.success(f"🌼 Predicted Species: **{species[prediction[0]]}**")

    st.subheader("Prediction Probabilities")
    prob_df = pd.DataFrame(
        prediction_proba,
        columns=species
    )
    st.dataframe(prob_df)
