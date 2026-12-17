# ATM Predictive Maintenance & Failure Risk API

An end-to-end supervised Machine Learning and FastAPI project that predicts the probability of ATM/POS terminal hardware failures (card reader jams, cash dispenser faults, overheating) within a 48-hour window using simulated IoT sensor telemetry.

## Overview

In banking and retail terminal networks, **reactive maintenance** waits until an ATM fails—causing unexpected downtime, customer complaints, and emergency technician dispatches. This project demonstrates a **predictive maintenance** workflow:

1. **Synthetic Telemetry Generation (`generate_data.py`):** Simulates 12,000 class-imbalanced ATM sensor records (`atm_telemetry.csv`) with nonlinear hardware stress interactions.
2. **Model Training & Threshold Tuning (`train_model.py`):** Trains a 150-tree `RandomForestClassifier` using a stratified 60/20/20 split (Train / Validation / Test), tunes the decision threshold on validation data using the **F2-score** to prioritize **Recall**, and serializes the model (`atm_model.joblib`) alongside evaluation metrics (`metrics.json`).
3. **Inference API & Monitoring UI (`app.py` + `dashboard.html`):** Serves a FastAPI REST backend with strict Pydantic input validation, interactive Swagger documentation (`/docs`), and a live browser monitoring dashboard (`/`).

---

## Tech Stack

* **Language:** Python 3.10+
* **Machine Learning & Data:** `scikit-learn`, `pandas`, `NumPy`, `joblib`
* **Backend & Validation:** `FastAPI`, `Uvicorn`, `Pydantic`
* **Frontend:** HTML5, CSS3, Vanilla JavaScript (Fetch API)

---

## Project Structure

```text
atm-predictive-maintenance/
├── generate_data.py      # Generates 12,000 simulated ATM telemetry records
├── train_model.py        # Trains Random Forest, optimizes F2 threshold, saves model & metrics
├── app.py                # FastAPI REST server (/predict, /health, /metrics, /)
├── dashboard.html        # Interactive real-time ATM monitoring dashboard
├── requirements.txt      # Python dependencies
└── README.md             # Project documentation
```

---

## Quick Start (Windows / VS Code)

### 1. Clone the Repository

```bash
git clone https://github.com/abhinaychowdarykurra/atm-predictive-maintenance.git
cd atm-predictive-maintenance
```

### 2. Set Up Virtual Environment & Install Dependencies

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3. Generate the Synthetic Dataset

```powershell
.\.venv\Scripts\python.exe generate_data.py
```

*Creates `atm_telemetry.csv` (12,000 rows).*

### 4. Train & Evaluate the Model

```powershell
.\.venv\Scripts\python.exe train_model.py
```

*Creates `atm_model.joblib` and `metrics.json`, and prints Test ROC-AUC, Recall, Precision, and Accuracy comparing the default `0.50` threshold against the F2-optimized threshold.*

### 5. Run the FastAPI Server & Dashboard

```powershell
.\.venv\Scripts\python.exe -m uvicorn app:app --reload
```

Open in your browser:

* **Visual Monitoring Dashboard:** `http://127.0.0.1:8000`
* **Interactive Swagger API Docs:** `http://127.0.0.1:8000/docs`

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the live visual ATM monitoring dashboard |
| `GET` | `/health` | Returns API and model loading status |
| `GET` | `/metrics` | Returns saved test-set evaluation metrics from `metrics.json` |
| `POST` | `/predict` | Accepts JSON sensor telemetry and returns 48-hour failure risk |

### Example Request (`POST /predict`)

```json
{
  "temperature_c": 72.0,
  "card_reader_jams_24h": 8,
  "dispenser_errors_24h": 10,
  "days_since_service": 80
}
```

### Example Response (`200 OK`)

```json
{
  "failure_probability": 0.9611,
  "failure_probability_pct": "96.11%",
  "predicted_failure_48h": true,
  "threshold_used": 0.14,
  "risk_tier": "High",
  "recommended_action": "Schedule urgent Level 2 technician inspection within 12 hours."
}
```

*Invalid out-of-range inputs (e.g., `temperature_c: 200`) are automatically rejected by Pydantic with `422 Unprocessable Entity`.*

---

## Key ML Design Decisions

* **Why Recall over Accuracy?** Real ATM fleets are heavily class-imbalanced (most terminals are healthy on a given day). Optimizing for **F2-score** lowers the alert threshold to catch more failing terminals before an outage occurs, accepting a controlled trade-off in false alarms.
* **Preventing Data Leakage:** The classification threshold is tuned strictly on the **Validation** split (20%), keeping the **Test** split (20%) untouched for final evaluation.
* **Synthetic Data Disclaimer:** Because real banking ATM telemetry is proprietary, this project uses simulated data to demonstrate the end-to-end ML engineering and API deployment workflow. Production deployment would require historical hardware logs, temporal validation, and model drift monitoring.