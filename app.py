
import streamlit as st
import pandas as pd
import pickle
from tensorflow.keras.models import load_model

# Page configuration
st.set_page_config(
    page_title="Salary Prediction",
    page_icon="💰",
    layout="centered"
)

# Custom design
st.title("💰 Estimated Salary Prediction")
st.write("Predict customer estimated salary using Deep Learning (ANN).")
st.divider()

# Load model and preprocessing files
@st.cache_resource
def load_files():
    model = load_model("model.h5", compile=False)

    with open("onehot_encoder_geo.pkl", "rb") as f:
        geo_encoder = pickle.load(f)

    with open("label_encoder_gender.pkl", "rb") as f:
        gender_encoder = pickle.load(f)

    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

    return model, geo_encoder, gender_encoder, scaler


model, geo_encoder, gender_encoder, scaler = load_files()

# User inputs
st.subheader("👤 Enter Customer Details")

col1, col2 = st.columns(2)

with col1:
    credit_score = st.number_input(
        "Credit Score", 300, 900, 650
    )

    geography = st.selectbox(
        "Geography",
        geo_encoder.categories_[0].tolist()
    )

    gender = st.selectbox(
        "Gender",
        gender_encoder.classes_.tolist()
    )

    age = st.number_input(
        "Age", 18, 100, 35
    )

    tenure = st.number_input(
        "Tenure", 0, 10, 5
    )

with col2:
    balance = st.number_input(
        "Balance", min_value=0.0, value=50000.0
    )

    products = st.selectbox(
        "Number of Products", [1, 2, 3, 4]
    )

    credit_card = st.selectbox(
        "Has Credit Card?", [1, 0],
        format_func=lambda x: "Yes" if x == 1 else "No"
    )

    active_member = st.selectbox(
        "Active Member?", [1, 0],
        format_func=lambda x: "Yes" if x == 1 else "No"
    )

    exited = st.selectbox(
        "Exited (Customer left bank)?", [0, 1],
        format_func=lambda x: "Yes" if x == 1 else "No"
    )

st.divider()

# Prediction button
if st.button("🔮 Predict Estimated Salary", use_container_width=True):

    # Encode gender
    gender_encoded = gender_encoder.transform([gender])[0]

    # Encode geography
    geo_encoded = geo_encoder.transform(
        [[geography]]
    ).toarray()

    geo_columns = geo_encoder.get_feature_names_out(
        ["Geography"]
    )

    # Create input dataframe
    input_data = pd.DataFrame([[
        credit_score,
        gender_encoded,
        age,
        tenure,
        balance,
        products,
        credit_card,
        active_member,
        exited
    ]], columns=[
        "CreditScore",
        "Gender",
        "Age",
        "Tenure",
        "Balance",
        "NumOfProducts",
        "HasCrCard",
        "IsActiveMember",
        "Exited"
    ])

    # Add geography columns
    geo_df = pd.DataFrame(
        geo_encoded,
        columns=geo_columns
    )

    input_data = pd.concat(
        [input_data, geo_df], axis=1
    )

    # Arrange columns in training order
    input_data = input_data[
        scaler.feature_names_in_
    ]

    # Scale input
    scaled_data = scaler.transform(input_data)

    # Predict salary
    prediction = model.predict(
        scaled_data, verbose=0
    )

    salary = float(prediction[0][0])

    # Display result
    st.success("Prediction Completed!")

    st.metric(
        "💰 Estimated Salary",
        f"{salary:,.2f}"
    )

    st.balloons()
