import streamlit as st
import pandas as pd
import numpy as np
import joblib

from tensorflow.keras.models import load_model

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------

st.set_page_config(
    page_title="Revenue Forecasting",
    page_icon="📈",
    layout="wide"
)

# --------------------------------------------------
# LOAD MODEL & SCALER
# --------------------------------------------------

@st.cache_resource
def load_artifacts():
    model = load_model("revenue_lstm.keras")
    scaler = joblib.load("scaler.pkl")
    return model, scaler

model, scaler = load_artifacts()

# --------------------------------------------------
# TITLE
# --------------------------------------------------

st.title("📈 Daily Revenue Forecasting using LSTM")
st.markdown(
    "Forecast future revenue using a trained LSTM model."
)

# --------------------------------------------------
# FILE UPLOAD
# --------------------------------------------------

uploaded_file = st.file_uploader(
    "Upload Revenue CSV",
    type=["csv"]
)

# --------------------------------------------------
# PROCESS FILE
# --------------------------------------------------

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.subheader("Dataset Preview")

    st.dataframe(df.head())

    # -------------------------------
    # VALIDATION
    # -------------------------------

    if "Revenue" not in df.columns:

        st.error(
            "CSV must contain a Revenue column."
        )

        st.stop()

    if len(df) < 30:

        st.error(
            "Dataset must contain at least 30 rows."
        )

        st.stop()

    # -------------------------------
    # HISTORICAL CHART
    # -------------------------------

    st.subheader("Historical Revenue")

    st.line_chart(
        df["Revenue"]
    )

    # -------------------------------
    # SCALE DATA
    # -------------------------------

    scaled_data = scaler.transform(
        df[["Revenue"]]
    )

    # -------------------------------
    # FORECAST DAYS
    # -------------------------------

    forecast_days = st.slider(
        "Select Forecast Days",
        min_value=1,
        max_value=30,
        value=7
    )

    # -------------------------------
    # FORECAST BUTTON
    # -------------------------------

    if st.button("Generate Forecast"):

        current_sequence = scaled_data[-30:]

        predictions = []

        for _ in range(forecast_days):

            pred = model.predict(
                current_sequence.reshape(
                    1,
                    30,
                    1
                ),
                verbose=0
            )

            predictions.append(
                pred[0][0]
            )

            current_sequence = np.vstack([
                current_sequence[1:],
                pred
            ])

        # ---------------------------
        # INVERSE TRANSFORM
        # ---------------------------

        predictions = np.array(
            predictions
        ).reshape(-1, 1)

        predictions = scaler.inverse_transform(
            predictions
        )

        # ---------------------------
        # RESULTS TABLE
        # ---------------------------

        result_df = pd.DataFrame({

            "Day": [
                f"Day {i}"
                for i in range(
                    1,
                    forecast_days + 1
                )
            ],

            "Forecast Revenue":
            predictions.flatten()

        })

        st.subheader(
            f"Next {forecast_days} Days Forecast"
        )

        st.dataframe(
            result_df,
            use_container_width=True
        )

        # ---------------------------
        # KPI
        # ---------------------------

        st.subheader("Forecast Summary")

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Average Revenue",
                f"{result_df['Forecast Revenue'].mean():,.0f}"
            )

        with col2:

            st.metric(
                "Maximum Revenue",
                f"{result_df['Forecast Revenue'].max():,.0f}"
            )

        with col3:

            st.metric(
                "Minimum Revenue",
                f"{result_df['Forecast Revenue'].min():,.0f}"
            )

        # ---------------------------
        # FORECAST CHART
        # ---------------------------

        st.subheader("Forecast Trend")

        chart_df = result_df.set_index(
            "Day"
        )

        st.line_chart(chart_df)

        # ---------------------------
        # DOWNLOAD CSV
        # ---------------------------

        csv = result_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(

            label="Download Forecast CSV",

            data=csv,

            file_name=
            "forecast_results.csv",

            mime="text/csv"
        )

else:

    st.info(
        "Upload a CSV file containing a Revenue column."
    )