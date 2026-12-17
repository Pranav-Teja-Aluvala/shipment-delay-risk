# Logistics ML Model with API

This project scores the risk that an order will take longer to ship than planned. The idea is to give a dispatcher a short list of orders to check while there is still time to act.

## System Architecture

See the [system architecture documentation](docs/architecture.md) for the training pipeline, application components, API workflow, and prediction flow.

## Data and results

I used the public [DataCo supply-chain data](https://data.mendeley.com/datasets/8gx2fvg2k6/2) because the brief did not provide its fictional Delhi cold-chain dataset. The benchmark measures late shipping and does not cover delivery-to-door timestamps, renamed hubs, or out-of-order scans.

The notebook compares logistic regression, random forest, histogram gradient boosting, and XGBoost using chronological training, validation, and holdout windows. It selects random forest on validation average precision and tunes it with randomized search. On 12,580 holdout orders, average precision was 0.860 versus 0.574 for the class-prevalence baseline, a 49.7% relative improvement.

The illustrative threshold of 0.21 caught all 7,227 late orders but flagged 5,025 on-time orders. That means reviewing 97.4% of orders. For a real team, I would measure review capacity and evaluate higher thresholds before using the alerts.

## Run it

1. Upload [logistics_training.ipynb](logistics_training.ipynb) to Google Colab and choose **Runtime → Run all**. The notebook downloads the data into its cloud runtime and produces metrics, SHAP plots, and a model.
2. Download the generated model from Colab and place it at `artifacts/model.joblib` in this checkout. Only load a model you generated or otherwise trust.
3. Run `docker build -t logistics-risk . && docker run --rm -p 8501:8501 logistics-risk`. Open [the dashboard](http://localhost:8501). With Python dependencies already installed, `python run.py` starts both services. The local FastAPI schema is available at [the API docs](http://127.0.0.1:8000/docs).
4. Run `python -m pytest -q` to check the data preparation and API behavior.

See the [model card](MODEL_CARD.md) for supported inputs and limitations.
