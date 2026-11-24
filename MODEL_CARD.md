# Model Card

## Intended use

A prototype for ranking DataCo orders by late-shipping risk at order confirmation. The score reflects this dataset and has not been calibrated on a live logistics network.

## Inputs and training

The model uses scheduled shipping days, shipping mode, market, order region, customer segment, order hour, and weekday. The notebook removes duplicates by order ID, filters to completed shipping statuses, and derives the target from actual versus planned shipping days. Completed outcomes are required before each training or validation cutoff. The split contains 40,692 training, 9,258 validation, and 12,580 holdout orders. Shipping dates and delivery statuses are excluded from model inputs.

## Holdout evaluation

| Measure | Value |
| --- | ---: |
| Average precision | 0.8602 |
| Prevalence baseline | 0.5745 |
| Relative improvement | 49.7% |
| Threshold | 0.21 |
| True negatives | 328 |
| False positives | 5,025 |
| False negatives | 0 |
| True positives | 7,227 |

The threshold minimizes an assumed validation cost of 1 per false alert and 5 per missed late order. This assumption has not been calibrated with logistics staff. The holdout alert rate was 97.4%. Use the notebook to examine global SHAP contributions and the explanation for one holdout order. SHAP describes model behavior without establishing causation.

## Limits

The public data lacks route, vehicle, hub history, and the final delivery timestamps described in the fictional use case. Generalization to other networks and API latency with the exported artifact remain unverified. The project does not include live drift monitoring. The notebook generates the model artifact in Google Colab.
