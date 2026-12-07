# FrauDtector: Credit Card Fraud Detection

A Flask web app that scores card transactions for fraud risk. It uses an XGBoost model that compares each
transaction with the card's recent spending behaviour.

**Results on six months of held-out future transactions (555,719 transactions, 2,145 fraud):**

| Metric | Value |
|---|---|
| PR-AUC | **0.959** |
| Recall (fraud caught) | **88.5%** of cases, **92.5%** of fraud dollars |
| Precision (alerts that were fraud) | **93.7%** |
| False positive rate | **0.02%** of legitimate transactions |

## Why there's a v2

The first version of this project used a 10k-row synthetic dataset and reported **99.4% accuracy**. On closer
inspection, that dataset was trivially separable:

- every transaction above **$277** was fraud;
- **100%** of transactions from one country were fraud;
- `transaction_id` was correlated (0.38) with the label.

The model was learning the data generator's rules, not fraud behaviour. On top of that, accuracy was used as
the headline metric with a 5% fraud rate, and the evaluation used a random split. v2 fixes all of this:

| | v1 | v2 |
|---|---|---|
| Data | 10k synthetic rows, rule-generated labels | 1.85M simulated transactions, ~1,000 cards, 2 years ([Sparkov](https://www.kaggle.com/datasets/kartik2112/fraud-detection)) |
| Fraud rate | 5% | 0.52% (realistic) |
| Split | Random 70/30 | **Time-based**: train on the past, test on the future |
| Metric | Accuracy | **PR-AUC**, precision/recall at a threshold chosen on validation |
| Features | Amount, country, type, category | + per-card **velocity features** (spend in last 24h, transaction count, time since last transaction, ratio to usual spend) |
| Train/serve | Notebook preprocessing duplicated by hand in the app | One shared `fraud_detection/features.py` module, covered by a parity test |

The v1 notebook is kept in [`notebooks/archive/`](notebooks/archive/) for reference.

## Approach

1. **EDA:** fraud clusters at specific amount ranges, is 10×+ more likely between 22:00 and 03:00, and varies by
   merchant category. None of these alone separates the classes.
2. **Feature engineering:** card-history features computed only from *earlier* transactions
   (`rolling(..., closed="left")`), so there is no look-ahead leakage.
3. **Model comparison** (validation PR-AUC):

   | | Basic features | + engineered features |
   |---|---|---|
   | Logistic regression | 0.16 | 0.41 |
   | XGBoost | 0.84 | **0.98** |

   The engineered features are the biggest improvement. Trees beat linear models because fraud signals interact
   ("large amount *for this card*, *at night*, *after a burst of spending*").
4. **Threshold:** chosen to maximise F1 on the validation period, then applied once to the test period.
5. **Error analysis:** missed frauds look like the cardholder's normal behaviour (~1.3× usual spend vs ~5.7× for
   caught fraud).

The full walkthrough is in [`notebooks/fraud_detection.ipynb`](notebooks/fraud_detection.ipynb).

## Project structure

```
fraud_detection/features.py   Feature engineering shared by training and serving
notebooks/fraud_detection.ipynb   EDA, modelling, evaluation, model export
models/                       Trained pipeline (joblib) + metadata (threshold, metrics)
main.py                       Flask app (web form + JSON API)
templates/, static/           UI
tests/                        App, validation and train/serve parity tests
scripts/download_data.sh      Fetches the dataset (verified by checksum)
```

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt

# Run the web app (the trained model is committed, no data needed)
flask --app main run        # http://127.0.0.1:5000

# Run tests
pytest

# Retrain: download ~500 MB of data, then run the notebook top to bottom
./scripts/download_data.sh
jupyter nbconvert --to notebook --execute --inplace notebooks/fraud_detection.ipynb
```

JSON API:

```bash
curl -X POST http://127.0.0.1:5000/api/predict -H 'Content-Type: application/json' -d '{
  "amount": 940.75, "merchant_category": "shopping_net", "timestamp": "2020-09-12T23:10",
  "cardholder_age": 42, "card_average_amount": 62, "hours_since_previous_transaction": 0.8,
  "transactions_last_24h": 6, "amount_spent_last_24h": 2350, "transactions_last_hour": 1
}'
# {"fraud_probability": 0.9959, "is_fraud": true, "threshold": 0.4595}
```

## Limitations and next steps

- **Simulated data.** Sparkov models realistic fraud *behaviour*, but real fraud adapts to detection systems. A
  production model needs drift monitoring and regular retraining.
- **Feature serving.** Velocity features need a low-latency store of recent card activity (e.g. Redis or a
  streaming feature store). In the demo the user enters them.
- **Cost-based threshold.** With real fraud-loss and review costs, I'd pick the threshold that minimises expected
  cost instead of maximising F1.
- **Label delay.** Chargebacks arrive weeks after the transaction, so the most recent labels are incomplete
  when retraining.
- **Explanations.** Per-prediction SHAP values would let an analyst see *why* a transaction was flagged.
