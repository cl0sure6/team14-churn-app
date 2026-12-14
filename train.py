"""Train and save the final model: the tuned RBF SVM from our Week 3 notebook.

Run once:  python train.py
Output:    model.joblib  (the app only loads this file; it never retrains)

Same data, split and hyperparameters as Team_14_Week3_Modelling.ipynb:
duplicates dropped, stratified 80/20 split with random_state=42,
SVC(kernel="rbf", C=100, gamma=0.1, class_weight="balanced") after StandardScaler.
"""
import joblib
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC

from features import RAW_FEATURES, engineer

RANDOM_STATE = 42

df = pd.read_csv("data/customer_churn.csv").drop_duplicates()
X = df[RAW_FEATURES]
y = df["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

model = Pipeline([
    ("features", FunctionTransformer(engineer)),
    ("scaler", StandardScaler()),
    ("model", SVC(kernel="rbf", C=100, gamma=0.1, class_weight="balanced", random_state=RANDOM_STATE)),
])
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print(classification_report(y_test, y_pred, target_names=["Stayed (0)", "Churned (1)"], digits=3))
cm = confusion_matrix(y_test, y_pred)
print("Confusion matrix [[TN FP] [FN TP]]:\n", cm)

# Must match the notebook's SVM result: 461 / 20 / 5 / 84.
assert cm.tolist() == [[461, 20], [5, 84]], "Model does not reproduce the notebook result"

joblib.dump(model, "model.joblib")
print("Saved model.joblib")
