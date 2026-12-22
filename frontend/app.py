
import streamlit as st
import requests

# Page configuration
st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="wide"
)

# Application title
st.title("🏠 House Price Prediction")
st.write(
    "Estimate the price of a house using Machine Learning."
)

st.divider()

# Input form
st.subheader("Enter House Information")

with st.form("house_form"):

    col1, col2 = st.columns(2)

    with col1:
        quality = st.slider(
            "Overall Quality",
            min_value=1,
            max_value=10,
            value=7
        )

        living_area = st.number_input(
            "Living Area (sq ft)",
            min_value=1,
            value=1500
        )

        garage_cars = st.number_input(
            "Garage Capacity",
            min_value=0,
            max_value=5,
            value=2
        )

        garage_area = st.number_input(
            "Garage Area (sq ft)",
            min_value=0,
            value=500
        )

        basement_area = st.number_input(
            "Basement Area (sq ft)",
            min_value=0,
            value=800
        )

    with col2:
        first_floor = st.number_input(
            "First Floor Area (sq ft)",
            min_value=1,
            value=1000
        )

        bathrooms = st.number_input(
            "Full Bathrooms",
            min_value=0,
            value=2
        )

        rooms = st.number_input(
            "Rooms Above Ground",
            min_value=1,
            value=6
        )

        year_built = st.number_input(
            "Year Built",
            min_value=1800,
            max_value=2026,
            value=2005
        )

        year_remodel = st.number_input(
            "Year Remodeled",
            min_value=1800,
            max_value=2026,
            value=2010
        )

    submitted = st.form_submit_button(
        "Predict House Price",
        use_container_width=True
    )

# Send data to FastAPI
if submitted:

    house_data = {
        "OverallQual": quality,
        "GrLivArea": living_area,
        "GarageCars": garage_cars,
        "GarageArea": garage_area,
        "TotalBsmtSF": basement_area,
        "1stFlrSF": first_floor,
        "FullBath": bathrooms,
        "TotRmsAbvGrd": rooms,
        "YearBuilt": year_built,
        "YearRemodAdd": year_remodel
    }

    try:
        response = requests.post(
            "http://127.0.0.1:8000/predict",
            json=house_data,
            timeout=30
        )

        if response.status_code == 200:

            result = response.json()

            st.success("Prediction completed successfully!")

            st.metric(
                "Estimated House Price",
                f"${result['predicted_price']:,.2f}"
            )

        else:
            st.error(f"API Error: {response.text}")

    except requests.exceptions.ConnectionError:
        st.error(
            "Cannot connect to FastAPI. "
            "Please start the backend server."
        )

    except requests.exceptions.RequestException as error:
        st.error(f"Request failed: {error}")

import pandas as pd

st.divider()

st.subheader("📊 Model Insights")
st.write(
    "Discover which house characteristics "
    "are most important for the prediction model."
)

try:
    response = requests.get(
        "http://127.0.0.1:8000/feature-importance",
        timeout=10
    )

    response.raise_for_status()

    importance_data = response.json()["feature_importance"]

    importance_df = pd.DataFrame(importance_data)

    importance_df["importance_percent"] = (
        importance_df["importance"] * 100
    )

    st.bar_chart(
        importance_df.set_index("feature")["importance_percent"],
        horizontal=True
    )

    st.dataframe(
        importance_df[["feature", "importance_percent"]],
        hide_index=True,
        use_container_width=True
    )

except requests.exceptions.RequestException as error:
    st.warning(f"Could not load model insights: {error}")

