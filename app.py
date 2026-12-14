from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

import features  # noqa: F401  (the saved Pipeline calls features.engineer)
from features import RAW_FEATURES

st.set_page_config(page_title="Churn Early-Warning", page_icon="📉")


@st.cache_resource
def load_model():
    # Trained once by train.py; the app never retrains.
    return joblib.load(Path(__file__).parent / "model.joblib")


model = load_model()

# Real customers from our test set, so the demo can start from known cases.
EXAMPLES = {
    "Enter my own values": None,
    "Example A: complained and inactive (test row 3072, really left)": {
        "Call  Failure": 28, "Complains": 1, "Subscription  Length": 35, "Charge  Amount": 0,
        "Seconds of Use": 1260, "Frequency of use": 53, "Frequency of SMS": 23,
        "Distinct Called Numbers": 19, "Age Group": 3, "Tariff Plan": 1, "Status": 2,
    },
    "Example B: active heavy user (test row 546, really stayed)": {
        "Call  Failure": 8, "Complains": 0, "Subscription  Length": 15, "Charge  Amount": 0,
        "Seconds of Use": 8333, "Frequency of use": 161, "Frequency of SMS": 52,
        "Distinct Called Numbers": 25, "Age Group": 4, "Tariff Plan": 1, "Status": 1,
    },
    "Example C: quiet leaver, no complaint (test row 2676, really left)": {
        "Call  Failure": 14, "Complains": 0, "Subscription  Length": 38, "Charge  Amount": 0,
        "Seconds of Use": 3410, "Frequency of use": 53, "Frequency of SMS": 48,
        "Distinct Called Numbers": 22, "Age Group": 3, "Tariff Plan": 1, "Status": 2,
    },
}

DEFAULTS = EXAMPLES["Example B: active heavy user (test row 546, really stayed)"]
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)


def fill_example():
    values = EXAMPLES[st.session_state["example"]]
    if values:
        for k, v in values.items():
            st.session_state[k] = v
    st.session_state.pop("result", None)


st.title("📉 Customer Churn Early-Warning")
st.write(
    "Enter a mobile customer's account details and usage, and the app predicts whether the "
    "customer is **likely to leave the operator (churn)** or stay. A retention team can use it "
    "to decide who should get a call or an offer first."
)

st.selectbox("Start from an example (optional)", list(EXAMPLES), key="example", on_change=fill_example)

st.subheader("Account")
c1, c2 = st.columns(2)
with c1:
    st.selectbox("Filed a complaint?", [0, 1], key="Complains",
                 format_func=lambda v: "Yes" if v == 1 else "No")
    st.selectbox("Status", [1, 2], key="Status",
                 format_func=lambda v: "Active" if v == 1 else "Inactive")
    st.selectbox("Tariff plan", [1, 2], key="Tariff Plan",
                 format_func=lambda v: "Pay as you go" if v == 1 else "Contractual")
with c2:
    st.number_input("Subscription length (months)", min_value=1, max_value=60, step=1,
                    key="Subscription  Length")
    st.slider("Charge amount level (0 = lowest, 10 = highest)", 0, 10, key="Charge  Amount")
    st.slider("Age group (1 = youngest, 5 = oldest)", 1, 5, key="Age Group")

st.subheader("Usage")
c3, c4 = st.columns(2)
with c3:
    st.number_input("Total seconds of calls", min_value=0, max_value=20000, step=10,
                    key="Seconds of Use")
    st.number_input("Number of calls", min_value=0, max_value=300, step=1, key="Frequency of use")
    st.number_input("Number of SMS", min_value=0, max_value=600, step=1, key="Frequency of SMS")
with c4:
    st.number_input("Distinct numbers called", min_value=0, max_value=100, step=1,
                    key="Distinct Called Numbers")
    st.number_input("Failed calls", min_value=0, max_value=40, step=1, key="Call  Failure")

if st.button("Predict", type="primary", use_container_width=True):
    X = pd.DataFrame([{f: st.session_state[f] for f in RAW_FEATURES}])
    st.session_state["result"] = (int(model.predict(X)[0]), float(model.decision_function(X)[0]))

if "result" in st.session_state:
    pred, score = st.session_state["result"]
    if pred == 1:
        st.error("### Prediction: likely to CHURN (leave)")
    else:
        st.success("### Prediction: likely to STAY")
    strength = "borderline" if abs(score) < 0.5 else ("fairly clear" if abs(score) < 1.5 else "clear")
    st.caption(
        f"Model score: {score:+.2f} (positive = churn side of the boundary, negative = stay side). "
        f"This case is **{strength}**."
    )

with st.expander("About the model"):
    st.markdown(
        """
- **Model:** Support Vector Machine with an RBF kernel (C = 100, gamma = 0.1, balanced class weights),
  saved as a scikit-learn Pipeline: feature preparation → StandardScaler → SVM.
- **Data:** Iranian Churn Dataset (UCI ML Repository, ID 563), 2,850 customers after removing duplicates;
  15.7% of them churned.
- **Test set (570 customers):** catches 84 of 89 churners (recall 0.944), F1 0.870 for the churn class,
  accuracy 0.956, 20 false alarms. Baseline Logistic Regression F1: 0.622.
- **Limitation:** customers who leave without complaining and still look active are the hardest to catch
  (4 of the 5 churners the model missed never complained; Example C is one of them).
        """
    )
