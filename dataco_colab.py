"""Train and evaluate on public DataCo data. Run in the Colab runtime."""
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

NUMERIC = ["promised_days", "order_hour", "order_weekday"]
CATEGORICAL = ["shipping_mode", "market", "order_region", "customer_segment"]
SOURCE_COLUMNS = {
    "Order Id": "order_id",
    "order date (DateOrders)": "placed_at",
    "shipping date (DateOrders)": "shipped_at",
    "Days for shipping (real)": "actual_days",
    "Days for shipment (scheduled)": "promised_days",
    "Shipping Mode": "shipping_mode",
    "Market": "market",
    "Order Region": "order_region",
    "Customer Segment": "customer_segment",
    "Delivery Status": "delivery_status",
}


def read_orders(path):
    frame = pd.read_csv(path, encoding="latin1", usecols=list(SOURCE_COLUMNS)).rename(columns=SOURCE_COLUMNS)
    frame = frame[frame.delivery_status.isin(["Late delivery", "Advance shipping", "Shipping on time"])]
    frame = frame.drop_duplicates("order_id").copy()
    for name in ["placed_at", "shipped_at"]:
        frame[name] = pd.to_datetime(frame[name], format="%m/%d/%Y %H:%M", errors="coerce")
    frame = frame.dropna(subset=["placed_at", "shipped_at", "actual_days", "promised_days"])
    frame = frame.sort_values("placed_at", kind="stable")
    frame["order_hour"] = frame.placed_at.dt.hour
    frame["order_weekday"] = frame.placed_at.dt.dayofweek
    frame["late"] = (frame.actual_days > frame.promised_days).astype(int)
    return frame


def train(path, out=Path("artifacts")):
    frame = read_orders(path)
    q1, q2 = frame.placed_at.quantile([.65, .8])
    training = frame[(frame.placed_at < q1) & (frame.shipped_at < q1)]
    validation = frame[(frame.placed_at >= q1) & (frame.placed_at < q2) & (frame.shipped_at < q2)]
    testing = frame[frame.placed_at >= q2]
    names = NUMERIC + CATEGORICAL
    x, y = training[names], training.late
    vx, vy = validation[names], validation.late
    tx, ty = testing[names], testing.late
    preprocess = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
        ("category", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                   OneHotEncoder(handle_unknown="ignore", sparse_output=False)), CATEGORICAL),
    ])
    models = {
        "logistic": (LogisticRegression(max_iter=500), {"C": [.1, 1, 10]}),
        "random_forest": (RandomForestClassifier(n_estimators=70, max_depth=10, n_jobs=2, random_state=42),
                          {"max_depth": [6, 10, 14], "min_samples_leaf": [5, 20]}),
        "hist_gradient_boosting": (HistGradientBoostingClassifier(max_iter=90, random_state=42),
                                  {"max_leaf_nodes": [7, 15, 31], "learning_rate": [.05, .1]}),
        "xgboost": (XGBClassifier(n_estimators=100, max_depth=4, n_jobs=2, random_state=42),
                    {"max_depth": [2, 4, 6], "learning_rate": [.04, .1]}),
    }
    weights = compute_sample_weight("balanced", y)
    comparison = {}
    for name, (estimator, _) in models.items():
        pipeline = make_pipeline(preprocess, estimator)
        step = pipeline.steps[-1][0]
        pipeline.fit(x, y, **{f"{step}__sample_weight": weights})
        comparison[name] = float(average_precision_score(vy, pipeline.predict_proba(vx)[:, 1]))
    choice = max(comparison, key=comparison.get)
    estimator, params = models[choice]
    model = make_pipeline(preprocess, estimator)
    step = model.steps[-1][0]
    cv = []
    for fit, evaluate in TimeSeriesSplit(3).split(training):
        cutoff = training.placed_at.iloc[evaluate[0]]
        fit = fit[training.shipped_at.iloc[fit].to_numpy() < cutoff.to_datetime64()]
        cv.append((fit, evaluate))
    search = RandomizedSearchCV(model, {f"{step}__{k}": v for k, v in params.items()},
                                n_iter=3, cv=cv, scoring="average_precision", random_state=42)
    search.fit(x, y, **{f"{step}__sample_weight": weights})
    model = search.best_estimator_
    validation_scores = model.predict_proba(vx)[:, 1]

    def cost(threshold):
        alerts = validation_scores >= threshold
        return int((alerts & (vy == 0)).sum() + 5 * (~alerts & (vy == 1)).sum())

    threshold = float(min(np.linspace(0, 1, 101), key=cost))
    scores = model.predict_proba(tx)[:, 1]
    ap, baseline = float(average_precision_score(ty, scores)), float(ty.mean())
    metrics = {
        "chosen_model": choice, "validation_average_precision": comparison,
        "test_average_precision": ap, "baseline_average_precision": baseline,
        "relative_lift": ap / baseline - 1, "threshold": threshold,
        "test_confusion_matrix": confusion_matrix(ty, scores >= threshold, labels=[0, 1]).tolist(),
        "split_sizes": [len(training), len(validation), len(testing)],
        "split_dates": [str(q1), str(q2)], "cost_fp": 1, "cost_fn": 5,
    }
    out.mkdir(exist_ok=True)
    joblib.dump({"model": model, "threshold": threshold, "metrics": metrics}, out / "model.joblib", compress=3)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return model, x, tx, metrics
