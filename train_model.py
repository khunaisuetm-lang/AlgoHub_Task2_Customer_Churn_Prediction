"""
Week 3 - Customer Churn Prediction
Trains a classification model on the IBM Telco Customer Churn dataset
and saves the model + preprocessing artifacts for the Streamlit app.
"""
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, confusion_matrix,
                              classification_report)

RANDOM_STATE = 42

# ---------- 1. Load data ----------
df = pd.read_csv("data/telco.csv")
print("Raw shape:", df.shape)

# ---------- 2. Cleaning ----------
# TotalCharges has some blank strings -> convert to numeric
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())

# Drop customerID (identifier, not predictive)
df.drop(columns=["customerID"], inplace=True)

# Target
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

# ---------- 3. EDA summary (printed to console/log) ----------
print("\nChurn rate:\n", df["Churn"].value_counts(normalize=True))
print("\nMissing values:\n", df.isnull().sum().sum())

# ---------- 4. Encode categoricals ----------
categorical_cols = df.select_dtypes(include="object").columns.tolist()
numeric_cols = [c for c in df.columns if c not in categorical_cols + ["Churn"]]

label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

feature_cols = categorical_cols + numeric_cols

X = df[feature_cols]
y = df["Churn"]

# ---------- 5. Train/test split ----------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

# ---------- 6. Scale numeric features ----------
scaler = StandardScaler()
X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()
X_train_scaled[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
X_test_scaled[numeric_cols] = scaler.transform(X_test[numeric_cols])

# ---------- 7. Train models & pick the best ----------
models = {
    "LogisticRegression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    "RandomForest": RandomForestClassifier(n_estimators=300, max_depth=8, random_state=RANDOM_STATE),
}

results = {}
best_model_name, best_model, best_f1 = None, None, -1

for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    preds = model.predict(X_test_scaled)
    proba = model.predict_proba(X_test_scaled)[:, 1]

    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds)
    rec = recall_score(y_test, preds)
    f1 = f1_score(y_test, preds)
    auc = roc_auc_score(y_test, proba)

    results[name] = dict(accuracy=acc, precision=prec, recall=rec, f1=f1, roc_auc=auc)
    print(f"\n=== {name} ===")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1 Score : {f1:.4f}")
    print(f"ROC AUC  : {auc:.4f}")
    print(confusion_matrix(y_test, preds))

    if f1 > best_f1:
        best_f1 = f1
        best_model_name = name
        best_model = model

print(f"\nBest model: {best_model_name} (F1={best_f1:.4f})")

# ---------- 8. Feature importance (if RandomForest wins) ----------
if best_model_name == "RandomForest":
    importances = pd.Series(best_model.feature_importances_, index=feature_cols)
    importances = importances.sort_values(ascending=False)
    print("\nTop features:\n", importances.head(10))
    importances.to_csv("feature_importance.csv")

# ---------- 9. Save everything the Streamlit app needs ----------
joblib.dump(best_model, "model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(label_encoders, "label_encoders.pkl")
joblib.dump({
    "feature_cols": feature_cols,
    "categorical_cols": categorical_cols,
    "numeric_cols": numeric_cols,
    "best_model_name": best_model_name,
    "metrics": results[best_model_name],
}, "metadata.pkl")

pd.DataFrame(results).T.to_csv("model_comparison.csv")
print("\nSaved model.pkl, scaler.pkl, label_encoders.pkl, metadata.pkl")
