"""Flask app serving the fraud detection model.

Routes:
    /              landing page
    /model         form to score a transaction
    /predict       POST: score the form submission, render the result
    /api/predict   POST JSON: score a transaction, return JSON
    /about         methodology and evaluation results
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

from fraud_detection.features import MERCHANT_CATEGORIES, build_single_input

PROJECT_ROOT = Path(__file__).parent
MODEL = joblib.load(PROJECT_ROOT / "models" / "fraud_model.joblib")
MODEL_METADATA = json.loads((PROJECT_ROOT / "models" / "model_meta.json").read_text())
DECISION_THRESHOLD = MODEL_METADATA["threshold"]

CATEGORY_LABELS = {
    "entertainment": "Entertainment", "food_dining": "Food & dining", "gas_transport": "Gas & transport",
    "grocery_net": "Grocery (online)", "grocery_pos": "Grocery (in store)", "health_fitness": "Health & fitness",
    "home": "Home", "kids_pets": "Kids & pets", "misc_net": "Miscellaneous (online)",
    "misc_pos": "Miscellaneous (in store)", "personal_care": "Personal care",
    "shopping_net": "Shopping (online)", "shopping_pos": "Shopping (in store)", "travel": "Travel",
}
assert set(CATEGORY_LABELS) == set(MERCHANT_CATEGORIES)

app = Flask(__name__)
app.jinja_env.globals["category_labels"] = CATEGORY_LABELS


class ValidationError(ValueError):
    pass


# field name -> (type, minimum, maximum)
NUMERIC_FIELDS = {
    "amount": (float, 0.01, 100_000),
    "cardholder_age": (float, 16, 110),
    "card_average_amount": (float, 0.01, 100_000),
    "transactions_last_hour": (int, 0, 100),
    "transactions_last_24h": (int, 0, 500),
    "amount_spent_last_24h": (float, 0, 1_000_000),
    "hours_since_previous_transaction": (float, 0, 24 * 365),
}


def parse_transaction(submitted_data) -> dict:
    """Validate raw form/JSON input and return clean model inputs."""
    transaction = {}
    for field_name, (field_type, minimum, maximum) in NUMERIC_FIELDS.items():
        raw_value = submitted_data.get(field_name)
        if raw_value in (None, ""):
            raise ValidationError(f"'{field_name}' is required.")
        try:
            value = field_type(raw_value)
        except (TypeError, ValueError):
            raise ValidationError(f"'{field_name}' must be a number.")
        if not minimum <= value <= maximum:
            raise ValidationError(f"'{field_name}' must be between {minimum:,} and {maximum:,}.")
        transaction[field_name] = value

    if transaction["transactions_last_hour"] > transaction["transactions_last_24h"]:
        raise ValidationError("Transactions in the last hour can't exceed transactions in the last 24 hours.")

    merchant_category = submitted_data.get("merchant_category")
    if merchant_category not in MERCHANT_CATEGORIES:
        raise ValidationError("Please choose a valid merchant category.")
    transaction["merchant_category"] = merchant_category

    try:
        timestamp = pd.Timestamp(submitted_data.get("timestamp"))
    except (TypeError, ValueError):
        raise ValidationError("Please provide a valid date and time.")
    if pd.isna(timestamp):
        raise ValidationError("Please provide a valid date and time.")
    transaction["timestamp"] = timestamp
    return transaction


def score_transaction(transaction: dict) -> dict:
    feature_row = build_single_input(**transaction)
    fraud_probability = float(MODEL.predict_proba(feature_row)[0, 1])
    return {
        "fraud_probability": round(fraud_probability, 4),
        "is_fraud": fraud_probability >= DECISION_THRESHOLD,
        "threshold": DECISION_THRESHOLD,
    }


@app.route("/")
def home():
    return render_template("index.html", metadata=MODEL_METADATA)


@app.route("/about")
def about():
    return render_template("about.html", metadata=MODEL_METADATA)


@app.route("/model")
def model_page():
    return render_template("model.html", categories=MERCHANT_CATEGORIES, form={})


@app.route("/predict", methods=["POST"])
def predict():
    try:
        transaction = parse_transaction(request.form)
    except ValidationError as error:
        return render_template("model.html", categories=MERCHANT_CATEGORIES, form=request.form,
                               error=str(error)), 400
    return render_template("result.html", result=score_transaction(transaction), transaction=transaction)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    submitted_data = request.get_json(silent=True)
    if not isinstance(submitted_data, dict):
        return jsonify(error="Expected a JSON object."), 400
    try:
        transaction = parse_transaction(submitted_data)
    except ValidationError as error:
        return jsonify(error=str(error)), 400
    return jsonify(score_transaction(transaction))


if __name__ == "__main__":
    app.run(debug=False)
