# 🏦 Loan Approval Prediction

A machine learning web application that predicts loan approval status using an XGBoost model, served via a Flask REST API with a browser-based frontend.

![LoanIQ Screenshot](<img width="1917" height="972" alt="screenshot" src="https://github.com/user-attachments/assets/9106b184-395c-4bf0-9e6d-307cb849109d" />
)

---

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [API Reference](#api-reference)
- [Model Details](#model-details)
- [Tech Stack](#tech-stack)

---

## Overview

This project takes applicant financial data as input and predicts whether a loan will be **Approved** or **Rejected**, along with a confidence score and risk tier. It includes a trained XGBoost classifier, a Flask backend API, and an HTML/CSS/JS frontend served directly from the app.

---

## Features

- ✅ Loan approval prediction with probability scores
- 📊 Risk tier classification — Low / Medium / High
- 🌐 Browser-based UI served from Flask
- 🔌 REST API for programmatic access
- 🛡️ Input validation and range checks
- ⚙️ Derived feature engineering (loan-to-income ratio, asset totals, etc.)

---

## Project Structure

```
loan_approval/
├── app.py                    # Flask API + frontend server
├── index.html                # Frontend UI
├── xgb_loan_model.pkl        # Trained XGBoost model
├── feature_columns.pkl       # Feature column order for inference
├── loan_approval_dataset.csv # Training dataset
├── requirements.txt          # Python dependencies
└── README.md
```

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/your-username/loan-approval-prediction.git
cd loan-approval-prediction
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the app

```bash
python app.py
```

Open your browser and go to **http://localhost:5000**

> **Note:** The `xgb_loan_model.pkl` and `feature_columns.pkl` files must be present before running. If missing, train the model first using the dataset provided.

---

## Usage

### Via Browser

Navigate to `http://localhost:5000` to use the frontend form. Fill in the applicant details and submit to get an instant prediction.

### Via API (curl)

```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "no_of_dependents": 2,
    "education": "Graduate",
    "self_employed": "No",
    "income_annum": 800000,
    "loan_amount": 2000000,
    "loan_term": 120,
    "cibil_score": 750,
    "residential_assets_value": 3000000,
    "commercial_assets_value": 500000,
    "luxury_assets_value": 200000,
    "bank_asset_value": 100000
  }'
```

**Sample Response:**

```json
{
  "loan_status": "Approved",
  "approved_probability": 0.9123,
  "rejected_probability": 0.0877,
  "confidence_percent": 91.23,
  "risk_tier": "Low Risk"
}
```

---

## API Reference

### `GET /`
Serves the frontend UI (`index.html`).

---

### `GET /features`
Returns the list of required input fields and valid categorical values.

**Response:**
```json
{
  "required_fields": ["no_of_dependents", "education", ...],
  "categorical_values": {
    "education": ["Graduate", "Not Graduate"],
    "self_employed": ["Yes", "No"]
  }
}
```

---

### `POST /predict`
Predicts loan approval for a given applicant.

**Request Body:**

| Field | Type | Description |
|---|---|---|
| `no_of_dependents` | int | Number of dependents (0–20) |
| `education` | string | `"Graduate"` or `"Not Graduate"` |
| `self_employed` | string | `"Yes"` or `"No"` |
| `income_annum` | float | Annual income |
| `loan_amount` | float | Requested loan amount |
| `loan_term` | int | Loan term in months (1–360) |
| `cibil_score` | int | Credit score (300–900) |
| `residential_assets_value` | float | Value of residential assets |
| `commercial_assets_value` | float | Value of commercial assets |
| `luxury_assets_value` | float | Value of luxury assets |
| `bank_asset_value` | float | Value of bank assets |

**Response:**

| Field | Type | Description |
|---|---|---|
| `loan_status` | string | `"Approved"` or `"Rejected"` |
| `approved_probability` | float | Probability of approval (0–1) |
| `rejected_probability` | float | Probability of rejection (0–1) |
| `confidence_percent` | float | Model confidence (%) |
| `risk_tier` | string | `"Low Risk"`, `"Medium Risk"`, or `"High Risk"` |

---

## Model Details

- **Algorithm:** XGBoost Classifier
- **Dataset:** `loan_approval_dataset.csv`
- **Engineered Features:**
  - `total_assets` — sum of all asset values
  - `loan_to_income_ratio` — loan amount / annual income
  - `loan_to_asset_ratio` — loan amount / total assets
  - `income_per_dependent` — income / (dependents + 1)
- **Risk Tiers:**
  - 🟢 Low Risk — approval probability ≥ 85%
  - 🟡 Medium Risk — approval probability 60–85%
  - 🔴 High Risk — approval probability < 60%

---

## Tech Stack

| Layer | Technology |
|---|---|
| ML Model | XGBoost |
| Backend | Flask, Flask-CORS |
| Data Processing | Pandas, NumPy |
| Model Serialization | Joblib |
| Frontend | HTML / CSS / JavaScript |

---

## License

This project is open-source and available under the [MIT License](LICENSE).
