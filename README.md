# Titanic Survival Predictor — Streamlit ML Web App (Project 05)

An interactive machine learning web application built with **Streamlit** and **Scikit-Learn** that predicts passenger survival probabilities on the RMS Titanic.

## Project Structure
- `app.py` — Streamlit user interface with `@st.cache_resource` model loading, input validation, and real-time `predict_proba` metrics.
- `model.joblib` — Pre-trained `DecisionTreeClassifier(max_depth=4, random_state=42)` serialized with `joblib`.
- `requirements.txt` — Python dependencies for Streamlit Community Cloud deployment.

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
