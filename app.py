# AI Satellite Health Monitoring Dashboard

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import joblib
from tensorflow.keras.models import load_model
from pathlib import Path


# Setting project paths
BASE_DIR = Path(__file__).resolve().parent.parent

RESULTS_PATH = BASE_DIR / "data" / "lstm_results.csv"
MODEL_PATH = BASE_DIR / "models" / "lstm_autoencoder.keras"
SCALER_PATH = BASE_DIR / "models" / "scaler.pkl"


# Loading saved anomaly results
@st.cache_data
def load_results():
    data = pd.read_csv(RESULTS_PATH)
    data["timestamp"] = pd.to_datetime(data["timestamp"])
    return data


# Loading the saved LSTM model
@st.cache_resource
def load_ai_model():
    return load_model(MODEL_PATH)


# Loading the saved scaler
@st.cache_resource
def load_scaler():
    return joblib.load(SCALER_PATH)


results_df = load_results()
lstm_model = load_ai_model()
scaler = load_scaler()


# Dashboard configuration
st.set_page_config(
    page_title="AI Satellite Health Monitor",
    layout="wide"
)


# Dashboard title
st.title("🛰️ AI Satellite Health Monitor")

st.write(
    "AI-based telemetry anomaly detection using an LSTM Autoencoder."
)


# Sidebar channel selection
st.sidebar.header("Telemetry Selection")

selected_channel = st.sidebar.selectbox(
    "Select Telemetry Channel",
    sorted(results_df["channel"].unique())
)


# Filtering selected channel
channel_data = results_df[
    results_df["channel"] == selected_channel
].sort_values("timestamp")


# Getting the latest telemetry event
latest_row = channel_data.iloc[-1]

latest_status = (
    "ANOMALY"
    if latest_row["prediction"] == 1
    else "NORMAL"
)


# Main dashboard metrics
col1, col2, col3, col4 = st.columns(4)


with col1:
    st.metric(
        "Current Status",
        latest_status
    )


with col2:
    st.metric(
        "Latest Anomaly Score",
        round(latest_row["anomaly_score"], 4)
    )


with col3:
    st.metric(
        "Current Severity",
        latest_row["severity"]
    )


with col4:
    st.metric(
        "Total Detected Anomalies",
        int((results_df["prediction"] == 1).sum())
    )

# Current satellite telemetry
st.subheader("Current Satellite Telemetry")

# Official OPS-SAT telemetry channel names
channel_names = {
    "CADC0872": "Magnetometer X",
    "CADC0873": "Magnetometer Y",
    "CADC0874": "Magnetometer Z",
    "CADC0884": "Photodiode 1",
    "CADC0886": "Photodiode 2",
    "CADC0888": "Photodiode 3",
    "CADC0890": "Photodiode 4",
    "CADC0892": "Photodiode 5",
    "CADC0894": "Photodiode 6"
}

# Display current value for each telemetry parameter
telemetry_channels = sorted(results_df["channel"].unique())

for i in range(0, len(telemetry_channels), 3):

    cols = st.columns(3)

    for j, channel in enumerate(
        telemetry_channels[i:i + 3]
    ):

        latest_channel = (
            results_df[
                results_df["channel"] == channel
            ]
            .sort_values("timestamp")
            .iloc[-1]
        )

        with cols[j]:

            st.metric(
                channel_names.get(channel, channel),
                round(latest_channel["value"], 6)
            )

            st.caption(channel)
# Latest event information
st.subheader("Latest Telemetry Event")

latest_event = pd.DataFrame({
    "Channel": [latest_row["channel"]],
    "Timestamp": [latest_row["timestamp"]],
    "Telemetry Value": [latest_row["value"]],
    "Anomaly Score": [latest_row["anomaly_score"]],
    "Severity": [latest_row["severity"]]
})

st.dataframe(
    latest_event,
    use_container_width=True,
    hide_index=True
)


# Severity summary
st.subheader("Severity Summary")

severity_counts = (
    results_df["severity"]
    .value_counts()
    .reindex(
        ["NORMAL", "WARNING", "ANOMALY"],
        fill_value=0
    )
    .reset_index()
)

severity_counts.columns = [
    "Severity",
    "Count"
]

st.dataframe(
    severity_counts,
    use_container_width=True,
    hide_index=True
)


# Telemetry graph with detected anomalies
st.subheader("Telemetry vs Time")

fig = go.Figure()


# Plotting telemetry values
fig.add_trace(
    go.Scatter(
        x=channel_data["timestamp"],
        y=channel_data["value"],
        mode="lines",
        name="Telemetry"
    )
)


# Selecting detected anomaly points
anomaly_points = channel_data[
    channel_data["prediction"] == 1
]


# Plotting anomaly points
fig.add_trace(
    go.Scatter(
        x=anomaly_points["timestamp"],
        y=anomaly_points["value"],
        mode="markers",
        name="Detected Anomaly",
        marker=dict(
            size=9,
            color="red"
        )
    )
)


fig.update_layout(
    title=f"Telemetry and Detected Anomalies — {selected_channel}",
    xaxis_title="Time",
    yaxis_title="Telemetry Value"
)


st.plotly_chart(
    fig,
    use_container_width=True
)


# Affected telemetry channels
st.subheader("Affected Telemetry Channels")

affected_channels = (
    results_df[results_df["prediction"] == 1]
    .groupby("channel")
    .size()
    .reset_index(name="Anomaly Count")
    .sort_values(
        "Anomaly Count",
        ascending=False
    )
)

st.dataframe(
    affected_channels,
    use_container_width=True,
    hide_index=True
)


# Highest scoring anomaly events
st.subheader("Highest Anomaly Events")

top_events = (
    results_df[
        results_df["prediction"] == 1
    ]
    .sort_values(
        "anomaly_score",
        ascending=False
    )
    [
        [
            "timestamp",
            "channel",
            "value",
            "anomaly_score",
            "severity"
        ]
    ]
    .head(100)
)

st.dataframe(
    top_events,
    use_container_width=True,
    hide_index=True

)
