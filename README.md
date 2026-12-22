# 🏠 House Price Prediction

A machine learning web app that estimates the price of a house from its characteristics. It uses a **FastAPI** backend and a **Streamlit** frontend.

## Features

- Price prediction from 10 house characteristics
- Simple web interface
- REST API with interactive documentation
- Feature importance chart showing what the model relies on most

## Inputs

| Feature | Description |
|---|---|
| OverallQual | Overall quality (1–10) |
| GrLivArea | Above-ground living area (sq ft) |
| GarageCars | Garage capacity (cars) |
| GarageArea | Garage area (sq ft) |
| TotalBsmtSF | Basement area (sq ft) |
| 1stFlrSF | First floor area (sq ft) |
| FullBath | Full bathrooms |
| TotRmsAbvGrd | Rooms above ground |
| YearBuilt | Year built |
| YearRemodAdd | Year remodeled |

## Model

The app uses a **Random Forest Regressor** (in a scikit-learn pipeline with median imputation), trained on 10 features with an 80/20 train/test split (`random_state=42`).

Settings: `n_estimators=200`, `max_depth=15`, `min_samples_split=5`, `min_samples_leaf=2`

### Performance on the test set (292 houses)

| Metric | Score |
|---|---|
| R² | 0.874 |
| MAE | $19,123 |

This is a regression model, so a confusion matrix does not apply.

### Model comparison (notebook experiments, 79 features)

| Model | Test R² | Test MAE |
|---|---|---|
| Linear Regression | 0.887 | $18,288 |
| Decision Tree | 0.796 | $27,674 |
| Random Forest | 0.891 | $17,885 |

## Tech Stack

Python, FastAPI, Uvicorn, Streamlit, pandas, scikit-learn, joblib, Jupyter Notebook

## Project Structure

```
House-Price-Prediction/
├── backend/
│   ├── main.py          # FastAPI app
│   ├── shemas.py        # Input data schema
│   └── evaluation.py    # Model evaluation
├── frontend/
│   └── app.py           # Streamlit interface
├── models/
│   └── house_price_model.joblib
├── notebooks/
│   └── house_price_analysis.ipynb
├── train.csv            # Training data
├── requirements.txt
└── README.md
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/House-Price-Prediction.git
cd House-Price-Prediction
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv

# Windows (PowerShell)
.\venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Start the backend

```bash
uvicorn backend.main:app --reload
```

API documentation: http://127.0.0.1:8000/docs

### 5. Start the frontend (in a second terminal)

```bash
streamlit run frontend/app.py
```

App: http://localhost:8501

## Disclaimer

Predictions are estimates for learning purposes, not professional property valuations.