# System Architecture

## Overview

Shipment Delay Risk is a machine learning application that estimates the probability of an order being shipped late. It uses historical DataCo supply-chain data to train a classification model and exposes predictions through a FastAPI service and Streamlit dashboard.

The system has two main stages:

1. **Model training:** Historical data is processed in Google Colab, where the training notebook evaluates candidate models and exports the selected model artifact.
2. **Prediction serving:** The trained model is loaded by FastAPI. Users submit shipment details through Streamlit, which communicates with the API to retrieve a risk score and review recommendation.

## Architecture Diagram

```mermaid
flowchart TB
    subgraph Training["Offline Model Training"]
        A["DataCo Supply Chain Dataset"]
        B["Google Colab / Training Notebook"]
        C["Data Preparation and Feature Engineering"]
        D["Model Evaluation and Selection"]
        E["Trained Model Artifact<br/>artifacts/model.joblib"]

        A --> B
        B --> C
        C --> D
        D --> E
    end

    subgraph Serving["Prediction Application"]
        F["User / Dispatcher"]
        G["Streamlit Dashboard<br/>dashboard.py"]
        H["HTTP Request<br/>HTTPX"]
        I["FastAPI Service<br/>api.py"]
        J["Input Validation<br/>Pydantic"]
        K["Load Model Artifact"]
        L["Prediction<br/>predict_proba"]
        M["Risk Score and Threshold"]
        N["Review Recommendation"]

        F --> G
        G --> H
        H -->|"POST /predict"| I
        I --> J
        J --> K
        E -.->|"Loaded at runtime"| K
        K --> L
        L --> M
        M --> N
        N -->|"JSON response"| G
        G --> F
    end
```

## Component Responsibilities

| Component | Responsibility |
|---|---|
| DataCo Dataset | Provides historical supply-chain data for model development. |
| Google Colab | Provides the environment for running the training notebook. |
| Training Notebook | Handles data preparation, feature engineering, model comparison and evaluation. |
| Model Artifact | Stores the exported trained model and its decision threshold. |
| FastAPI | Exposes health-check and prediction endpoints. |
| Pydantic | Validates incoming shipment details. |
| Streamlit | Provides the interactive interface for entering shipment information and viewing predictions. |
| HTTPX | Sends prediction requests from Streamlit to FastAPI. |

## Prediction Workflow

1. The user enters shipment details in the Streamlit dashboard.
2. Streamlit constructs a JSON payload containing the shipment features.
3. HTTPX sends the payload to the FastAPI `/predict` endpoint.
4. FastAPI validates the input using the Shipment Pydantic model.
5. The trained model artifact is loaded when required.
6. The model calculates the probability of late shipment using `predict_proba()`.
7. The API compares the risk score against the stored decision threshold.
8. FastAPI returns the risk score, threshold and review recommendation as JSON.
9. Streamlit displays the result to the user.

## API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Checks API readiness and model artifact availability. |
| POST | `/predict` | Accepts shipment details and returns a delay-risk prediction. |

## Application Startup

The `run.py` script starts the FastAPI service using Uvicorn, waits for the health endpoint to become ready, and then launches the Streamlit dashboard.

The application can also be packaged and started using the provided Dockerfile.

## Important Notes

- The model is trained separately from the prediction application.
- The exported model artifact must be placed at `artifacts/model.joblib`.
- The API validates shipment inputs before generating predictions.
- The decision threshold is stored with the model artifact.
- Predictions are based on the DataCo benchmark and should not be treated as calibrated live-delivery probabilities.
- The application is intended as a shipment-risk screening tool to help identify orders for further review.

## Related Files

- `logistics_training.ipynb` – Model training and evaluation.
- `dataco_colab.py` – DataCo-related processing.
- `api.py` – FastAPI prediction service.
- `dashboard.py` – Streamlit user interface.
- `run.py` – Application startup orchestration.
- `MODEL_CARD.md` – Model details, supported inputs and limitations.
- `Dockerfile` – Container configuration.
