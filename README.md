# Customer Churn Early-Warning (Team 14)

A Streamlit app that predicts whether a mobile customer is likely to **churn (leave the operator)**
or stay. It uses our best model from the course project: an RBF-kernel SVM trained on the
[Iranian Churn Dataset](https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset)
(UCI ML Repository, CC BY 4.0).

| File | What it is |
| --- | --- |
| `app.py` | The Streamlit app: inputs, Predict button, prediction |
| `model.joblib` | The saved model (Pipeline: feature preparation → StandardScaler → SVM). The app only loads it |
| `features.py` | Feature preparation used inside the Pipeline (Average Call Length, 0/1 encoding, log1p) |
| `train.py` | Re-creates `model.joblib` from the data; checks it matches the notebook (confusion matrix 461/20/5/84) |
| `data/customer_churn.csv` | The dataset (only needed by `train.py`) |
| `requirements.txt` | Library versions; scikit-learn 1.8.0 is the version the model was trained with |

## Model performance (test set, 570 customers)

- Catches 84 of 89 churners (recall 0.944), F1 for the churn class 0.870, accuracy 0.956, 20 false alarms
- 5-fold CV F1 on the training set: 0.866 ± 0.012; baseline Logistic Regression test F1: 0.622

## Run locally (backup for the demo)

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Push this folder to a **public** GitHub repository.
2. On share.streamlit.io, sign in with GitHub → **Create app** → pick the repository, branch `main`,
   main file `app.py`. Under **Advanced settings**, choose Python **3.12**.
3. Click **Deploy**, then open the link on a phone to check it.

## Demo examples (real test-set customers)

All three are in the app's "Start from an example" list, so they can be loaded in one click
and then edited live.

| Example | Key values | Truth | App says |
| --- | --- | --- | --- |
| A, row 3072 | Complained, inactive, 1,260 s of calls, 53 calls, 28 failed calls | Left | **Churn** (score +1.65) |
| B, row 546 | No complaint, active, 8,333 s of calls, 161 calls | Stayed | **Stay** (score −9.72) |
| C, row 2676 | No complaint, inactive, 3,410 s of calls, 53 calls | Left | **Stay**: a known miss, shows the limitation |

Easy live tweak: load Example A, then set "Filed a complaint?" to No **and** Status to Active. The
prediction flips to Stay (score −1.67). Changing only one of the two keeps it at Churn (+1.00 / +1.22),
which shows the model combines signals rather than relying on a single column.
