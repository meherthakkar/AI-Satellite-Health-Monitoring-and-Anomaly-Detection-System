# 🛰️ AI-Based Satellite Health Monitoring and Anomaly Detection System

## 📌 Project Overview

An AI-based satellite health monitoring system designed to detect abnormal telemetry patterns using historical data from the European Space Agency (ESA) OPS-SAT satellite.

The project explores Machine Learning and Deep Learning techniques for anomaly detection and subsystem health monitoring through an interactive Streamlit dashboard.

## 🎯 Objectives

- Analyse historical satellite telemetry.
- Detect abnormal sensor readings and unusual patterns.
- Compare Machine Learning and Deep Learning models.
- Monitor Power, Thermal and Attitude subsystems.
- Visualise telemetry trends and anomaly scores.

## 🧠 Machine Learning Models

- Isolation Forest
- Dense Autoencoder
- LSTM Autoencoder

## 🛠️ Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- TensorFlow and Keras
- Streamlit
- Matplotlib and Plotly
- Jupyter Notebook
- Git and GitHub

## 📊 Dataset

The project uses historical ESA OPS-SAT telemetry, including magnetometer readings, photodiode readings and satellite housekeeping parameters.

## ⚙️ System Workflow

1. Data collection
2. Data preprocessing and cleaning
3. Feature normalisation
4. Model training
5. Anomaly detection
6. Performance evaluation
7. Dashboard visualisation

## 📂 Repository Structure

- `data/` — Telemetry datasets and model results
- `models/` — Trained LSTM model and preprocessing scaler
- `app.py` — Application source code
- `01_dataset_exploration.ipynb` — Exploratory data analysis
- `README.md` — Project documentation

  ## 🖥️ Streamlit Dashboard

### 1. OPS-SAT-AD Anomaly Detection

![Anomaly Detection Dashboard](anomaly%20detection.jpeg)

The dashboard displays anomaly scores, telemetry readings,
severity classifications and model evaluation metrics.

### 2. ESA OPS-SAT UHF Health Monitor

![Satellite Health Monitor](esa%20ops-sat.jpeg)

The dashboard visualises Attitude, Power and Thermal
subsystem health using historical satellite telemetry.

**Note:** The system uses historical telemetry, not a live
satellite feed. Health classifications are project-defined
and are not official ESA classifications.


## 🚀 Future Scope

- Real-time satellite telemetry monitoring
- Automated anomaly alerts
- Adaptive learning
- Advanced multivariate anomaly detection
- Integration with satellite communication systems

## 👩‍💻 Project Team

- Vaishnavi Rathod
- Meher Thakkar
- Poorva Vyas

**Project Guide:** Dr. Jayashree Khanapuri

**Department:** Electronics and Telecommunication Engineering

**Institute:** K. J. Somaiya Institute of Technology, Mumbai

**Academic Year:** 2026–2027

## 📚 Acknowledgements

European Space Agency (ESA), OPS-SAT mission team and OPS-SAT-AD benchmark researchers.

## 📌 Project Status

Academic minor project. Additional training notebooks, models and the latest dashboard implementation are being consolidated.

The system uses historical telemetry and is not an official ESA monitoring tool.
