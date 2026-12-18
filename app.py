
import streamlit as st
import joblib
import pandas as pd
import numpy as np

# --------------------------------------------------
# Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Real Estate Investment Advisor",
    page_icon="🏠",
    layout="wide"
)

# --------------------------------------------------
# Load Trained Models
# --------------------------------------------------

regression_model = joblib.load(
    "models/linear_regression.pkl"
)

regression_scaler = joblib.load(
    "models/standard_scaler.pkl"
)

classification_model = joblib.load(
    "models/logistic_regression.pkl"
)

classification_scaler = joblib.load(
    "models/classification_scaler.pkl"
)

# --------------------------------------------------
# Load Frequency Mappings
# --------------------------------------------------

city_mapping = joblib.load(
    "encoded/city_mapping.pkl"
)

locality_mapping = joblib.load(
    "encoded/locality_mapping.pkl"
)

# --------------------------------------------------
# Load Location Data
# --------------------------------------------------

df_locations = pd.read_csv(
    "india_housing_prices.csv",
    usecols=["State", "City", "Locality"]
)

# --------------------------------------------------
# Application Title
# --------------------------------------------------

st.title("🏠 Real Estate Investment Advisor")

st.write(
    "Predict Future Property Prices and Identify "
    "Good Investment Opportunities."
)

st.divider()

st.header("🏡 Property Details")

# --------------------------------------------------
# 1. Location Details
# --------------------------------------------------

st.subheader("📍 1. Location Details")

col1, col2, col3 = st.columns(3)

with col1:
    states = sorted(
        df_locations["State"].dropna().unique()
    )

    state = st.selectbox(
        "Select State",
        states
    )

with col2:
    cities = sorted(
        df_locations.loc[
            df_locations["State"] == state,
            "City"
        ].dropna().unique()
    )

    city = st.selectbox(
        "Select City",
        cities
    )

with col3:
    localities = sorted(
        df_locations.loc[
            (df_locations["State"] == state) &
            (df_locations["City"] == city),
            "Locality"
        ].dropna().unique()
    )

    locality = st.selectbox(
        "Select Locality",
        localities
    )

st.divider()

# --------------------------------------------------
# 2. Property Details
# --------------------------------------------------

st.subheader("🏘️ 2. Property Details")

col1, col2, col3 = st.columns(3)

with col1:
    property_type = st.selectbox(
        "Property Type",
        ["Apartment", "Villa", "Independent House"]
    )

with col2:
    bhk = st.number_input(
        "BHK",
        min_value=1,
        max_value=10,
        value=2
    )

with col3:
    size = st.number_input(
        "Size (SqFt)",
        min_value=100,
        value=1000
    )

st.divider()

# --------------------------------------------------
# 3. Price Details
# --------------------------------------------------

st.subheader("💰 3. Price Details")

col1, col2 = st.columns(2)

with col1:
    price = st.number_input(
        "Price (Lakhs)",
        min_value=0.1,
        value=50.0
    )

with col2:
    price_per_sqft_rupees = (
        price * 100000
    ) / size

    st.metric(
        "Price per SqFt",
        f"₹{price_per_sqft_rupees:,.2f}"
    )

# Model feature calculation
price_per_sqft = round(
    price / size,
    2
)

st.divider()

# --------------------------------------------------
# 4. Building Details
# --------------------------------------------------

st.subheader("🏢 4. Building Details")

col1, col2, col3, col4 = st.columns(4)

with col1:
    year_built = st.number_input(
        "Year Built",
        min_value=1950,
        max_value=2026,
        value=2020
    )

with col2:
    age_of_property = 2025 - year_built

    st.metric(
        "Age of Property",
        f"{age_of_property} Years"
    )

with col3:
    floor_no = st.number_input(
        "Floor Number",
        min_value=0,
        value=1
    )

with col4:
    total_floors = st.number_input(
        "Total Floors",
        min_value=1,
        value=5
    )

st.divider()

# --------------------------------------------------
# 5. Nearby Facilities
# --------------------------------------------------

st.subheader("🏫 5. Nearby Facilities")

col1, col2 = st.columns(2)

with col1:
    nearby_schools = st.number_input(
        "Nearby Schools",
        min_value=0,
        value=2
    )

with col2:
    nearby_hospitals = st.number_input(
        "Nearby Hospitals",
        min_value=0,
        value=2
    )

st.divider()

# --------------------------------------------------
# 6. Other Property Features
# --------------------------------------------------

st.subheader("✨ 6. Other Property Features")

col1, col2, col3 = st.columns(3)

with col1:
    furnished_status = st.selectbox(
        "Furnished Status",
        [
            "Unfurnished",
            "Semi-furnished",
            "Furnished"
        ]
    )

    public_transport = st.selectbox(
        "Public Transport Accessibility",
        ["Low", "Medium", "High"]
    )

with col2:
    parking_space = st.selectbox(
        "Parking Space",
        ["No", "Yes"]
    )

    security = st.selectbox(
        "Security",
        ["No", "Yes"]
    )

with col3:
    facing = st.selectbox(
        "Facing",
        ["North", "South", "East", "West"]
    )

    owner_type = st.selectbox(
        "Owner Type",
        ["Owner", "Builder", "Broker"]
    )

availability_status = st.selectbox(
    "Availability Status",
    [
        "Ready_to_Move",
        "Under_Construction"
    ]
)

st.divider()




# --------------------------------------------------
# Submit Button - Predict Property Investment
# --------------------------------------------------

if st.button(
    "Submit Property Details",
    type="primary"
):

    if floor_no > total_floors:

        st.warning(
            "Floor Number cannot exceed Total Floors."
        )

    else:

        # ------------------------------------------
        # 1. Frequency Encoding
        # ------------------------------------------

        city_encoded = city_mapping.get(city)
        locality_encoded = locality_mapping.get(locality)

        if city_encoded is None or locality_encoded is None:

            st.error(
                "City or Locality mapping not found."
            )

        else:

            # --------------------------------------
            # 2. Ordinal Encoding
            # --------------------------------------

            furnished_encoded = {
                "Unfurnished": 0,
                "Semi-furnished": 1,
                "Furnished": 2
            }[furnished_status]

            transport_encoded = {
                "Low": 0,
                "Medium": 1,
                "High": 2
            }[public_transport]

            parking_encoded = {
                "No": 0,
                "Yes": 1
            }[parking_space]

            security_encoded = {
                "No": 0,
                "Yes": 1
            }[security]

            availability_encoded = {
                "Under_Construction": 0,
                "Ready_to_Move": 1
            }[availability_status]

            # --------------------------------------
            # 3. Prepare Input Features
            # --------------------------------------

            input_data = {
                "BHK": bhk,
                "Size_in_SqFt": size,
                "Price_in_Lakhs": price,
                "Price_per_SqFt": price_per_sqft,
                "Year_Built": year_built,
                "Floor_No": floor_no,
                "Total_Floors": total_floors,
                "Age_of_Property": age_of_property,
                "Nearby_Schools": nearby_schools,
                "Nearby_Hospitals": nearby_hospitals,
                "City": city_encoded,
                "Locality": locality_encoded,
                "Furnished_Status": furnished_encoded,
                "Public_Transport_Accessibility": transport_encoded,
                "Parking_Space": parking_encoded,
                "Security": security_encoded,
                "Availability_Status": availability_encoded
            }

            # --------------------------------------
            # 4. Property Type One-Hot Encoding
            # --------------------------------------

            for property_name in [
                "Apartment",
                "Independent House",
                "Villa"
            ]:

                input_data[
                    f"Property_Type_{property_name}"
                ] = (
                    1 if property_type == property_name else 0
                )

            # --------------------------------------
            # 5. Facing One-Hot Encoding
            # --------------------------------------

            for direction in [
                "East", "North", "South", "West"
            ]:

                input_data[
                    f"Facing_{direction}"
                ] = (
                    1 if facing == direction else 0
                )

            # --------------------------------------
            # 6. Owner Type One-Hot Encoding
            # --------------------------------------

            for owner in [
                "Broker", "Builder", "Owner"
            ]:

                input_data[
                    f"Owner_Type_{owner}"
                ] = (
                    1 if owner_type == owner else 0
                )

            # --------------------------------------
            # 7. State One-Hot Encoding
            # --------------------------------------

            state_categories = [
                "Andhra Pradesh", "Assam", "Bihar",
                "Chhattisgarh", "Delhi", "Gujarat",
                "Haryana", "Jharkhand", "Karnataka",
                "Kerala", "Madhya Pradesh",
                "Maharashtra", "Odisha", "Punjab",
                "Rajasthan", "Tamil Nadu", "Telangana",
                "Uttar Pradesh", "Uttarakhand",
                "West Bengal"
            ]

            for state_name in state_categories:

                input_data[
                    f"State_{state_name}"
                ] = (
                    1 if state == state_name else 0
                )

            # --------------------------------------
            # 8. Create Input DataFrame
            # --------------------------------------

            input_df = pd.DataFrame([input_data])

            # --------------------------------------
            # 9. Regression Prediction
            # --------------------------------------

            try:

                regression_features = (
                    regression_scaler.feature_names_in_
                )

                regression_input = input_df[
                    list(regression_features)
                ]

                regression_scaled = (
                    regression_scaler.transform(
                        regression_input
                    )
                )

                future_price = (
                    regression_model.predict(
                        regression_scaled
                    )[0]
                )

                # ----------------------------------
                # 10. Classification Prediction
                # ----------------------------------

                classification_features = (
                    classification_scaler.feature_names_in_
                )

                classification_input = input_df[
                    list(classification_features)
                ]

                classification_scaled = (
                    classification_scaler.transform(
                        classification_input
                    )
                )

                investment_prediction = (
                    classification_model.predict(
                        classification_scaled
                    )[0]
                )

                investment_probability = (
                    classification_model.predict_proba(
                        classification_scaled
                    )[0]
                )

                # Probability for class 1
                class_one_index = list(
                    classification_model.classes_
                ).index(1)

                confidence = (
                    investment_probability[
                        class_one_index
                    ] * 100
                )

                # ----------------------------------
                # 11. Display Prediction Results
                # ----------------------------------

                st.success(
                    "Prediction completed successfully!"
                )

                st.divider()

                st.subheader(
                    "📊 Property Investment Prediction"
                )

                col1, col2 = st.columns(2)

                with col1:

                    if investment_prediction == 1:

                        st.metric(
                            "Good Investment?",
                            "Yes"
                        )

                    else:

                        st.metric(
                            "Good Investment?",
                            "No"
                        )

                    st.caption(
                        f"Model confidence: {confidence:.2f}%"
                    )

                with col2:

                    st.metric(
                        "Estimated Price After 5 Years",
                        f"₹{future_price:.2f} Lakhs"
                    )

            except Exception as e:

                st.error(
                    f"Prediction error: {e}"
                )
