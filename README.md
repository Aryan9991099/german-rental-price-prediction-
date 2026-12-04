# German Rental Price Prediction

A machine learning project for estimating monthly base rent for apartments in Germany. It includes an interactive Streamlit app, a FastAPI prediction API, and a notebook/script for exploratory analysis and model training.

## Project files

- `app.py` — Streamlit interface for entering property details, viewing rent estimates, and storing recent predictions.
- `api.py` — FastAPI service with health, model metadata, and prediction endpoints.
- `PREDICTIVE_ANALYSIS.ipynb` and `predictive_analysis.py` — data exploration, cleaning, model training, and evaluation workflow.
- `best_german_rental_model.pkl` — trained model loaded by the app and API.
- `german_housing.db` and `rental_predictions.db` — SQLite database files. The Streamlit app creates prediction history in `rental_predictions.db` as needed.

## Requirements

Python 3.9 or newer is recommended. Install the packages used by the app, API, and analysis:

```bash
pip install streamlit fastapi "uvicorn[standard]" pandas numpy scikit-learn joblib matplotlib seaborn jupyter
```

The Streamlit app also expects the source dataset `immo_data.csv` in the project root. It is not included in this repository, so obtain the dataset separately and place it beside `app.py` before running the app. The notebook and training script also read `immo_data.csv` from the current directory.

## Run the Streamlit app

```bash
streamlit run app.py
```

## Run the API

```bash
uvicorn api:app --reload
```

Open `http://127.0.0.1:8000/docs` for interactive API documentation.

### API endpoints

- `GET /` — service status and documentation path.
- `GET /health` — health check.
- `GET /metadata` — model information and required input features.
- `POST /predict` — estimate monthly base rent in EUR. The JSON body must include every feature listed by `/metadata`.

## Notes

The model file was serialized with Python's `joblib`; use a compatible Python and scikit-learn environment when loading it. The notebook contains the model analysis and training workflow.
