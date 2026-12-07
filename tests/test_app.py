import pandas as pd
import pytest

from fraud_detection.features import FEATURES, build_features, build_single_input
from main import app

NORMAL_TRANSACTION = {
    "amount": "54.20", "merchant_category": "grocery_pos", "timestamp": "2020-09-12T11:30",
    "cardholder_age": "42", "card_average_amount": "62", "hours_since_previous_transaction": "7.5",
    "transactions_last_24h": "3", "amount_spent_last_24h": "150", "transactions_last_hour": "0",
}
SUSPICIOUS_TRANSACTION = {
    "amount": "940.75", "merchant_category": "shopping_net", "timestamp": "2020-09-12T23:10",
    "cardholder_age": "42", "card_average_amount": "62", "hours_since_previous_transaction": "0.8",
    "transactions_last_24h": "6", "amount_spent_last_24h": "2350", "transactions_last_hour": "1",
}


@pytest.fixture
def client():
    app.config["TESTING"] = True
    return app.test_client()


@pytest.mark.parametrize("path", ["/", "/model", "/about"])
def test_pages_render(client, path):
    assert client.get(path).status_code == 200


def test_presets_score_as_expected(client):
    normal = client.post("/api/predict", json=NORMAL_TRANSACTION).get_json()
    suspicious = client.post("/api/predict", json=SUSPICIOUS_TRANSACTION).get_json()
    assert normal["is_fraud"] is False
    assert suspicious["is_fraud"] is True
    assert suspicious["fraud_probability"] > normal["fraud_probability"]


def test_form_predict_renders_result(client):
    response = client.post("/predict", data=SUSPICIOUS_TRANSACTION)
    assert response.status_code == 200
    assert b"Likely fraud" in response.data


@pytest.mark.parametrize("invalid_fields", [
    {"amount": "-5"},
    {"amount": "abc"},
    {"merchant_category": "casino"},
    {"timestamp": "not a date"},
    {"transactions_last_hour": "5", "transactions_last_24h": "2"},
])
def test_invalid_input_rejected(client, invalid_fields):
    submission = {**NORMAL_TRANSACTION, **invalid_fields}
    assert client.post("/predict", data=submission).status_code == 400
    assert client.post("/api/predict", json=submission).status_code == 400


def test_missing_field_rejected(client):
    submission = {field: value for field, value in NORMAL_TRANSACTION.items() if field != "cardholder_age"}
    assert client.post("/api/predict", json=submission).status_code == 400


def test_single_input_matches_training_features():
    """The app's feature builder must produce exactly what the model was trained on."""
    raw_transactions = pd.DataFrame({
        "trans_date_trans_time": ["2020-01-01 10:00:00", "2020-01-01 22:30:00", "2020-01-01 23:00:00",
                                  "2020-01-02 09:00:00"],
        "cc_num": [1, 1, 1, 2],
        "category": ["grocery_pos", "shopping_net", "shopping_net", "travel"],
        "amt": [40.0, 300.0, 900.0, 12.0],
        "dob": ["1980-01-01"] * 4,
        "is_fraud": [0, 1, 1, 0],
    })
    training_features = build_features(raw_transactions)
    third_transaction = training_features.iloc[2]  # card 1's third transaction: has 1h and 24h history

    assert third_transaction.transactions_last_hour == 1
    assert third_transaction.transactions_last_24h == 2
    assert third_transaction.amount_spent_last_24h == 340.0
    assert third_transaction.card_average_amount == pytest.approx(170.0)

    serving_features = build_single_input(
        amount=third_transaction.amount,
        merchant_category=third_transaction.merchant_category,
        timestamp=third_transaction.timestamp,
        cardholder_age=third_transaction.cardholder_age,
        transactions_last_hour=third_transaction.transactions_last_hour,
        transactions_last_24h=third_transaction.transactions_last_24h,
        amount_spent_last_24h=third_transaction.amount_spent_last_24h,
        hours_since_previous_transaction=third_transaction.hours_since_previous_transaction,
        card_average_amount=third_transaction.card_average_amount,
    )
    expected = training_features.loc[[2], FEATURES].reset_index(drop=True)
    pd.testing.assert_frame_equal(serving_features, expected, check_dtype=False)
