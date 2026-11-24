import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
import api
from dataco_colab import SOURCE_COLUMNS, read_orders

def test_order_preprocessing_keeps_one_row_per_order(tmp_path):
    values = [1, "1/1/2025 08:00", "1/4/2025 08:00", 3, 2, "First Class",
              "Europe", "Western Europe", "Consumer", "Late delivery"]
    csv = tmp_path / "orders.csv"
    pd.DataFrame([values, values], columns=list(SOURCE_COLUMNS)).to_csv(csv, index=False)
    frame = read_orders(csv)
    assert len(frame) == 1
    assert frame.iloc[0].order_hour == 8
    assert frame.iloc[0].late == 1

EXAMPLE = dict(promised_days=2, order_hour=13, order_weekday=0, shipping_mode="First Class",
               market="Europe", order_region="Western Europe", customer_segment="Consumer")

def test_predict_applies_threshold(monkeypatch):
    class FixedModel:
        def predict_proba(self, frame):
            assert frame.iloc[0].shipping_mode == "First Class"
            return np.array([[.2, .8]])

    monkeypatch.setattr(api, "load_artifact", lambda: {"model": FixedModel(), "threshold": .6})
    response = TestClient(api.app).post("/predict", json=EXAMPLE)
    assert response.status_code == 200
    assert response.json() == {"risk_score": .8, "threshold": .6, "review_recommended": True}

def test_predict_rejects_invalid_timestamp_feature():
    response = TestClient(api.app).post("/predict", json={**EXAMPLE, "order_hour": 24})
    assert response.status_code == 422
