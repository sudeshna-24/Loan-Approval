"""
Loan Approval Prediction — Flask API
=====================================
Run:  python app.py
API:  http://localhost:5000

Endpoints:
  GET  /          → health check
  POST /predict   → predict loan approval
  GET  /features  → list expected input fields
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd
import numpy as np
import os

# ── App Setup ────────────────────────────────────────────────────────────────
app = Flask(__name__)
CORS(app)   # Allow requests from the HTML frontend

# ── Load Model ───────────────────────────────────────────────────────────────
BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH   = os.path.join(BASE_DIR, "xgb_loan_model.pkl")
FEATURE_PATH = os.path.join(BASE_DIR, "feature_columns.pkl")

try:
    model    = joblib.load(MODEL_PATH)
    features = joblib.load(FEATURE_PATH)
    print(f"✅ Model loaded  : {MODEL_PATH}")
    print(f"✅ Features loaded: {len(features)} columns")
except FileNotFoundError as e:
    print(f"❌ ERROR: {e}")
    print("   Run the Jupyter notebook first to generate model files.")
    model, features = None, None


# ── Feature Engineering ───────────────────────────────────────────────────────
def build_features(data: dict) -> pd.DataFrame:
    """
    Accepts raw JSON input, encodes + engineers features,
    returns a DataFrame aligned to training feature columns.
    """
    df = pd.DataFrame([data])

    # Encode categoricals
    df["education"]     = 0 if str(data.get("education", "")).strip().lower() == "graduate" else 1
    df["self_employed"] = 1 if str(data.get("self_employed", "")).strip().lower() == "yes" else 0

    # Numeric casts (safe)
    numeric_fields = [
        "no_of_dependents", "income_annum", "loan_amount", "loan_term",
        "cibil_score", "residential_assets_value", "commercial_assets_value",
        "luxury_assets_value", "bank_asset_value"
    ]
    for col in numeric_fields:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    # Derived features
    df["total_assets"] = (
        df["residential_assets_value"] +
        df["commercial_assets_value"] +
        df["luxury_assets_value"] +
        df["bank_asset_value"]
    )
    df["loan_to_income_ratio"] = df["loan_amount"] / (df["income_annum"] + 1)
    df["loan_to_asset_ratio"]  = df["loan_amount"] / (df["total_assets"] + 1)
    df["income_per_dependent"] = df["income_annum"] / (df["no_of_dependents"] + 1)

    return df[features]


# ── Routes ────────────────────────────────────────────────────────────────────
@app.route("/", methods=["GET"])
def health():
    return jsonify({
        "status"    : "running",
        "api"       : "Loan Approval Prediction",
        "model_ready": model is not None,
        "endpoints" : {
            "GET  /"        : "Health check",
            "POST /predict" : "Predict loan approval",
            "GET  /features": "List expected input fields"
        }
    })


@app.route("/features", methods=["GET"])
def get_features():
    return jsonify({
        "required_fields": [
            "no_of_dependents", "education", "self_employed",
            "income_annum", "loan_amount", "loan_term", "cibil_score",
            "residential_assets_value", "commercial_assets_value",
            "luxury_assets_value", "bank_asset_value"
        ],
        "categorical_values": {
            "education"    : ["Graduate", "Not Graduate"],
            "self_employed": ["Yes", "No"]
        }
    })


@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({"error": "Model not loaded. Run the Jupyter notebook first."}), 503

    # ── Parse Input ──────────────────────────────────────────────────────────
    data = request.get_json(force=True, silent=True)
    if not data:
        return jsonify({"error": "Invalid JSON body."}), 400

    required_fields = [
        "no_of_dependents", "education", "self_employed",
        "income_annum", "loan_amount", "loan_term", "cibil_score",
        "residential_assets_value", "commercial_assets_value",
        "luxury_assets_value", "bank_asset_value"
    ]
    missing = [f for f in required_fields if f not in data]
    if missing:
        return jsonify({"error": f"Missing required fields: {missing}"}), 400

    # ── Validate Ranges ──────────────────────────────────────────────────────
    validations = {
        "cibil_score"     : (300, 900),
        "loan_term"       : (1, 360),
        "no_of_dependents": (0, 20),
    }
    for field, (lo, hi) in validations.items():
        val = data.get(field)
        if val is not None and not (lo <= float(val) <= hi):
            return jsonify({"error": f"{field} must be between {lo} and {hi}."}), 400

    # ── Predict ──────────────────────────────────────────────────────────────
    try:
        X_input     = build_features(data)
        prediction  = int(model.predict(X_input)[0])
        probability = model.predict_proba(X_input)[0].tolist()

        # 0 = Approved, 1 = Rejected (LabelEncoder order)
        status      = "Rejected" if prediction == 1 else "Approved"
        approved_p  = round(probability[0], 4)
        rejected_p  = round(probability[1], 4)
        confidence  = round(max(probability) * 100, 2)

        # Risk tier
        if approved_p >= 0.85:
            risk = "Low Risk"
        elif approved_p >= 0.60:
            risk = "Medium Risk"
        else:
            risk = "High Risk"

        return jsonify({
            "loan_status"          : status,
            "approved_probability" : approved_p,
            "rejected_probability" : rejected_p,
            "confidence_percent"   : confidence,
            "risk_tier"            : risk,
        })

    except Exception as e:
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500


# ── Entry Point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "="*50)
    print("  🏦  Loan Approval Prediction API")
    print("  📡  http://localhost:5000")
    print("="*50 + "\n")
    app.run(debug=True, host="0.0.0.0", port=5000)