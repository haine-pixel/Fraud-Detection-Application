"""Feature engineering shared by training (notebook) and serving (Flask app).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Every raw dataset column -> readable name used everywhere else.
RAW_COLUMN_NAMES = {
    "trans_date_trans_time": "timestamp",
    "cc_num": "card_number",
    "merchant": "merchant_name",
    "category": "merchant_category",
    "amt": "amount",
    "first": "first_name",
    "last": "last_name",
    "gender": "gender",
    "street": "street_address",
    "city": "city",
    "state": "state",
    "zip": "zip_code",
    "lat": "customer_latitude",
    "long": "customer_longitude",
    "city_pop": "city_population",
    "job": "occupation",
    "dob": "date_of_birth",
    "trans_num": "transaction_id",
    "unix_time": "unix_timestamp",
    "merch_lat": "merchant_latitude",
    "merch_long": "merchant_longitude",
    "is_fraud": "is_fraud",
}

MERCHANT_CATEGORIES = [
    "entertainment", "food_dining", "gas_transport", "grocery_net", "grocery_pos",
    "health_fitness", "home", "kids_pets", "misc_net", "misc_pos",
    "personal_care", "shopping_net", "shopping_pos", "travel",
]

CATEGORICAL_FEATURES = ["merchant_category"]

NUMERIC_FEATURES = [
    "amount",
    "log_amount",
    "hour_of_day",
    "is_night",
    "day_of_week",
    "cardholder_age",
    # Card-history ("velocity") features: computed only from the card's
    # *previous* transactions, so there is no look-ahead leakage.
    "transactions_last_hour",
    "transactions_last_24h",
    "amount_spent_last_24h",
    "hours_since_previous_transaction",
    "card_average_amount",
    "amount_vs_card_average",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Used when a card has no history yet (its first ever transaction).
NO_HISTORY_HOURS = 24 * 30


def _time_features(timestamps: pd.Series) -> pd.DataFrame:
    hour_of_day = timestamps.dt.hour
    return pd.DataFrame({
        "hour_of_day": hour_of_day,
        "is_night": ((hour_of_day >= 22) | (hour_of_day <= 3)).astype(int),
        "day_of_week": timestamps.dt.dayofweek,
    }, index=timestamps.index)


def _card_history_features(transactions: pd.DataFrame) -> pd.DataFrame:
    """Velocity features per card using only strictly-earlier transactions.

    Expects `transactions` sorted by (card_number, timestamp) with a unique index.
    """
    by_card = transactions.groupby("card_number", sort=False)
    amounts_by_card_over_time = (
        transactions.set_index("timestamp").groupby("card_number", sort=False)["amount"]
    )

    # closed="left" excludes the current transaction from its own window.
    last_hour_window = amounts_by_card_over_time.rolling("1h", closed="left")
    last_day_window = amounts_by_card_over_time.rolling("24h", closed="left")
    transactions_last_hour = last_hour_window.count().fillna(0).to_numpy()
    transactions_last_24h = last_day_window.count().fillna(0).to_numpy()
    amount_spent_last_24h = last_day_window.sum().fillna(0).to_numpy()

    previous_timestamp = by_card["timestamp"].shift(1)
    hours_since_previous = (
        (transactions["timestamp"] - previous_timestamp).dt.total_seconds() / 3600
    ).fillna(NO_HISTORY_HOURS)

    number_of_previous_transactions = by_card.cumcount()
    total_previous_spend = by_card["amount"].cumsum() - transactions["amount"]
    card_average_amount = (
        total_previous_spend / number_of_previous_transactions.replace(0, np.nan)
    ).fillna(transactions["amount"])

    return pd.DataFrame({
        "transactions_last_hour": transactions_last_hour,
        "transactions_last_24h": transactions_last_24h,
        "amount_spent_last_24h": amount_spent_last_24h,
        "hours_since_previous_transaction": hours_since_previous.to_numpy(),
        "card_average_amount": card_average_amount.to_numpy(),
    }, index=transactions.index)


def build_features(raw_transactions: pd.DataFrame) -> pd.DataFrame:
    """Turn raw Sparkov transactions into model features.
    """
    transactions = raw_transactions.rename(columns=RAW_COLUMN_NAMES)
    transactions["timestamp"] = pd.to_datetime(transactions["timestamp"])
    date_of_birth = pd.to_datetime(transactions["date_of_birth"])

    transactions = transactions.reset_index(drop=True)
    transactions["original_position"] = np.arange(len(transactions))
    transactions = transactions.sort_values(
        ["card_number", "timestamp", "original_position"], kind="stable"
    ).reset_index(drop=True)

    features = pd.concat([
        transactions[["original_position", "timestamp", "card_number", "amount", "merchant_category"]],
        _card_history_features(transactions),
        _time_features(transactions["timestamp"]),
    ], axis=1)
    features["cardholder_age"] = (transactions["timestamp"] - date_of_birth).dt.days / 365.25
    features["log_amount"] = np.log1p(features["amount"])
    features["amount_vs_card_average"] = features["amount"] / features["card_average_amount"].clip(lower=1.0)
    if "is_fraud" in transactions:
        features["is_fraud"] = transactions["is_fraud"].to_numpy()

    return (features.sort_values("original_position")
            .drop(columns="original_position")
            .reset_index(drop=True))


def build_single_input(
    *,
    amount: float,
    merchant_category: str,
    timestamp: pd.Timestamp,
    cardholder_age: float,
    transactions_last_hour: int,
    transactions_last_24h: int,
    amount_spent_last_24h: float,
    hours_since_previous_transaction: float,
    card_average_amount: float,
) -> pd.DataFrame:
    """Build one feature row for live scoring from a web form.

    In production these card-history values would come from a feature store;
    in the demo the user supplies them directly.
    """
    feature_row = {
        "amount": amount,
        "log_amount": float(np.log1p(amount)),
        "merchant_category": merchant_category,
        "cardholder_age": cardholder_age,
        "transactions_last_hour": transactions_last_hour,
        "transactions_last_24h": transactions_last_24h,
        "amount_spent_last_24h": amount_spent_last_24h,
        "hours_since_previous_transaction": hours_since_previous_transaction,
        "card_average_amount": card_average_amount,
        "amount_vs_card_average": amount / max(card_average_amount, 1.0),
    }
    feature_row.update(_time_features(pd.Series([timestamp])).iloc[0].to_dict())
    return pd.DataFrame([feature_row])[FEATURES]
