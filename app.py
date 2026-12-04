
import streamlit as st
import pandas as pd
import joblib
import sqlite3
from datetime import datetime

st.set_page_config(
    page_title="German Rental Price Predictor",
    page_icon="🏠",
    layout="wide"
)

st.title("German Housing Rental Price Prediction")
st.write("Machine Learning Based Rental Price Estimation")

# Load trained model
@st.cache_resource
def load_model():
    return joblib.load("best_german_rental_model.pkl")

try:
    model = load_model()
except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()

# Create database
conn = sqlite3.connect("rental_predictions.db")
conn.execute("""
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    predicted_rent REAL,
    created_at TEXT
)
""")
conn.commit()
conn.close()

# Obtain the feature names from the trained model
features = list(model.feature_names_in_)

# Load original dataset to identify correct input types
training_data = pd.read_csv("immo_data.csv")

# Get the features used during model training
features = list(model.feature_names_in_)

# Check that all model features exist in the dataset
missing_features = [
    col for col in features if col not in training_data.columns
]

if missing_features:
    st.error(f"Missing dataset columns: {missing_features}")
    st.stop()

st.subheader("Enter Property Details")

values = {}

with st.form("prediction_form"):

    for feature in features:

        if pd.api.types.is_numeric_dtype(training_data[feature]):

            default_value = training_data[feature].median()

            if pd.isna(default_value):
                default_value = 0.0

            values[feature] = st.number_input(
                feature,
                value=float(default_value)
            )

        else:
            options = sorted(
                training_data[feature]
                .dropna()
                .unique()
                .tolist(),
                key=str
            )

            if not options:
                options = ["Unknown"]

            values[feature] = st.selectbox(
                feature,
                options=options
            )

    submitted = st.form_submit_button(
        "Predict Monthly Rent"
    )

if submitted:

    input_data = pd.DataFrame(
        [values],
        columns=features
    )

    try:
        prediction = float(model.predict(input_data)[0])

        st.success(
            f"Estimated Monthly Base Rent: €{prediction:,.2f}"
        )

        conn = sqlite3.connect("rental_predictions.db")

        conn.execute(
            """
            INSERT INTO predictions
            (predicted_rent, created_at)
            VALUES (?, ?)
            """,
            (prediction, datetime.now().isoformat())
        )

        conn.commit()
        conn.close()

    except Exception as e:
        st.error(f"Prediction error: {e}")

st.divider()

st.subheader("Prediction History")

conn = sqlite3.connect("rental_predictions.db")

history = pd.read_sql_query(
    """
    SELECT id, predicted_rent, created_at
    FROM predictions
    ORDER BY id DESC
    LIMIT 10
    """,
    conn
)

conn.close()

if not history.empty:
    history["predicted_rent"] = history["predicted_rent"].map(
        lambda x: f"€{x:,.2f}"
    )
    st.dataframe(history, use_container_width=True)
else:
    st.info("No predictions recorded yet.")