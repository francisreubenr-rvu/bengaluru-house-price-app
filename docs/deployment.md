# Deploying and monitoring

## Streamlit Community Cloud

1. Keep the repository public. Streamlit's free tier reads public repositories.
2. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub.
3. Click **New app**, then **Deploy a public app from GitHub**.
4. Set the branch to `main`, the main file to `app.py`, and Python to `3.12` under Advanced settings.
5. Click **Deploy**. Streamlit installs `requirements.txt` and serves the app.

Every push to `main` deploys again. Train on the same Python version you deploy on, so the saved model loads cleanly.

## What to watch afterwards

| Signal | What to look for | Where |
|---|---|---|
| Speed and errors | Slow or failed requests | Streamlit logs |
| Data drift | Areas, rooms or locations unlike the training data | Logged inputs against `data/bengaluru_house_data.csv` |
| Concept drift | Growing error on recent sales | Check again, then rerun `train_model.py` |
| Resources | CPU and memory | Streamlit metrics |

Once predictions are logged, Evidently AI or Prometheus with Grafana can track drift and errors.
