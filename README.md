# Credit Card Fraud Detection

Finds fraudulent card payments in a dataset where only 1 in 600 is fraud, and serves the model through a Flask API with a small dashboard.

Built with Python, scikit-learn, imbalanced-learn, Flask and Docker.

## Results

Measured once on a 20% test set (56,746 transactions, 95 of them fraud) that was not used for training or for choosing anything.

| Precision | Recall | F1 | PR-AUC | ROC-AUC |
|---|---|---|---|---|
| 95.8% | 72.6% | 0.826 | 0.818 | 0.977 |

It flagged 72 transactions. 69 were fraud and 3 were not. It missed 26 frauds.

Accuracy isn't listed because it means nothing here: a model that never flags anything would score 99.8%.

Five-fold cross-validation on the training set chose the model:

| Model | PR-AUC | ROC-AUC |
|---|---|---|
| Logistic Regression | 0.753 ± 0.024 | 0.981 |
| **Random Forest** | **0.842 ± 0.028** | 0.982 |

All numbers are in `models/metrics.json`, which `train.py` writes.

## Avoiding inflated scores

- 1,081 duplicate rows are removed before splitting, so copies can't land in both sets.
- Scaling and SMOTE run inside the pipeline, so they only see training data.
- The decision threshold (0.68) comes from cross-validation predictions, not the test set.

## Run it

```bash
pip install -r requirements.txt
python app.py        # http://localhost:5000
```

The trained model is included. Or use Docker: `docker compose up --build`

To train it yourself, download [creditcard.csv from Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) into `data/`, then run `python train.py`. It takes a few minutes.

Tests: `pip install -r requirements-dev.txt && python -m pytest`

## API

| Endpoint | What it does |
|---|---|
| `POST /predict` | Scores one transaction: `{"features": [30 numbers]}` |
| `POST /batch_predict` | Scores up to 10,000: `{"records": [[30 numbers], ...]}` |
| `GET /model_info` | Model name, threshold, feature order and scores |
| `GET /health` | Health check |

The 30 features are `Time`, `V1` to `V28`, then `Amount`.

```json
{"prediction": 1, "label": "FRAUD", "fraud_score": 0.9943, "threshold": 0.6796}
```

## Limits

- The data covers two days in September 2013, so it says little about fraud today.
- `V1` to `V28` are anonymised, so real transactions can't be scored without the original transformation.
- `fraud_score` ranks risk. SMOTE shifts it, so don't read it as a probability.
- With 95 frauds in the test set, one more or fewer catch moves recall by about a point.

## Credits

Started from Intellipaat's fraud detection tutorial. The training, evaluation and API have since been rewritten. The dataset comes from the ULB Machine Learning Group. MIT licence.
