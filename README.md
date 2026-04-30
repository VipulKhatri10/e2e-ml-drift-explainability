# 🫀 E2E ML Drift & Explainability: Heart Disease Predictor

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.95+-009688.svg)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.22+-FF4B4B.svg)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A high-fidelity End-to-End Machine Learning project featuring a Heart Disease prediction system with integrated **Model Explainability (SHAP)** and **Data Drift Monitoring (Evidently AI)**.

---

## 🌟 Overview

This repository showcases a production-grade machine learning workflow. It goes beyond simple prediction by providing human-readable explanations for every model decision and a robust monitoring system to detect distribution shifts in real-time.

### ✨ Key Features

*   **🎯 Predictive Modeling**: High-performance XGBoost classifier trained on processed heart disease data.
*   **🧠 Local Explainability**: Deep-dive into specific predictions using SHAP waterfall plots, showing exactly which features pushed the risk higher or lower.
*   **📡 Real-time API**: Scalable FastAPI backend for model serving with automatic data logging for drift analysis.
*   **📊 Interactive Dashboard**: Modern Streamlit UI for clinical data entry and visual results.
*   **🚨 Drift Monitoring**: Integrated Evidently AI pipeline to detect data drift, ensuring model reliability over time.
*   **🐳 One-Click Deployment**: Fully containerized architecture using Docker Compose.

---

## 🏗️ Project Architecture

```text
.
├── api/                # 🌐 FastAPI Backend
│   ├── main.py         # Prediction logic & logging
│   └── Dockerfile      # Backend containerization
├── app/                # 🎨 Streamlit Frontend
│   ├── app.py          # Dashboard & SHAP visualizations
│   └── Dockerfile      # Frontend containerization
├── src/                # ⚙️ Core Logic
│   ├── drift_monitor.py # Drift detection pipeline
│   ├── preprocess.py    # Feature engineering
│   └── train.py         # Model training script
├── data/               # 📂 Data Storage (Ignored via .gitignore)
├── models/             # 🤖 Serialized Models (Ignored via .gitignore)
├── notebooks/          # 📓 EDA & Experiments
├── docker-compose.yml  # 🛠️ Orchestration
└── requirements.txt    # 📦 Dependencies
```

---

## 🚀 Getting Started

### 1. Installation

Clone the repository and set up a virtual environment:

```bash
git clone https://github.com/VipulKhatri10/e2e-ml-drift-explainability.git
cd e2e-ml-drift-explainability
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Execution

#### Using Docker (Recommended)
Launch the entire stack (API + Dashboard) with one command:
```bash
docker-compose up --build
```
*   **Frontend**: [http://localhost:8501](http://localhost:8501)
*   **API Docs**: [http://localhost:8000/docs](http://localhost:8000/docs)

#### Manual Start
1.  **Backend**: `uvicorn api.main:app --reload`
2.  **Frontend**: `streamlit run app/app.py`

---

## 📉 Monitoring Drift

To analyze how your live data compares to the training distribution:
```bash
python src/drift_monitor.py
```
This generates an interactive `drift_report.html` in the `data/` directory, highlighting feature shifts and statistical anomalies.

---

## 📜 License

Distributed under the **MIT License**. See `LICENSE` for more information.

## 🤝 Contact

**Vipul Khatri** - [@VipulKhatri10](https://github.com/VipulKhatri10)
