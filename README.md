# Customer Churn Prediction — Week 3

Predicts whether a telecom customer will churn, using the IBM Telco Customer
Churn dataset (7,043 customers, 20 features).

## Contents
- `train_model.py` – loads data, cleans it, trains Logistic Regression & Random
  Forest, picks the best by F1 score, saves the model + preprocessing objects.
- `app.py` – Streamlit web app: interactive form → live churn prediction.
- `model.pkl`, `scaler.pkl`, `label_encoders.pkl`, `metadata.pkl` – trained
  artifacts used by the app (already generated, no need to retrain).
- `data/telco.csv` – the dataset.
- `requirements.txt` – dependencies for deployment.

## Model performance
- Best model: **Logistic Regression**
- Accuracy ~80%, ROC AUC ~0.84

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy live on Streamlit Community Cloud (free)
1. Create a new GitHub repo and push this whole folder to it (including the
   `.pkl` files and `data/telco.csv`).
2. Go to https://share.streamlit.io and sign in with your GitHub account.
3. Click **"Create app"** → choose your repo, branch `main`, and set the main
   file path to `app.py`.
4. Click **Deploy**. In 1–2 minutes you'll get a public URL like
   `https://your-app-name.streamlit.app` that you can share as your live demo.

If you'd rather retrain the model yourself before deploying, just run
`python train_model.py` first — it regenerates the `.pkl` files.
