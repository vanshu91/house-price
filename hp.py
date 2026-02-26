import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# Title
st.title("🏠 House Price Prediction App")

# Load Data
@st.cache_data
def load_data():
    return pd.read_csv("house_price.csv")

df = load_data()

st.subheader("Dataset Preview")
st.dataframe(df)

# Features & Target
X = df[["Size_sqft", "Bedrooms", "Age_years"]]
y = df["Price"]

# Train Model
model = LinearRegression()
model.fit(X, y)

st.subheader("Enter House Details")

# User Inputs
size = st.slider("Size (sqft)", int(df.Size_sqft.min()), int(df.Size_sqft.max()), 1000)
bedrooms = st.slider("Bedrooms", int(df.Bedrooms.min()), int(df.Bedrooms.max()), 3)
age = st.slider("Age (years)", int(df.Age_years.min()), int(df.Age_years.max()), 5)

# Prediction
if st.button("Predict Price"):
    prediction = model.predict([[size, bedrooms, age]])
    st.success(f"💰 Estimated Price: ${prediction[0]:,.2f}")

# Model Info
st.subheader("Model Coefficients")
coef_df = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": model.coef_
})
st.dataframe(coef_df)

st.write(f"Intercept: {model.intercept_:.2f}")

import streamlit as st

# ---------- Background Image ----------
st.markdown(
    """
    <style>
    .stApp {
        background-image: url("https://harbaughrealestate.com/posts/images/house-with-price-graph-background.webp");
        background-size: cover;
        background-position: center;
        background-repeat: no-repeat;
        background-attachment: fixed;
    }
    </style>
    """,
    unsafe_allow_html=True
)
# --------------------------------------




