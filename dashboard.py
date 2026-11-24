"""Dispatch screen for the local shipment risk API."""
import os

import httpx
import streamlit as st

api = os.getenv("RISK_API_URL", "http://127.0.0.1:8000")
st.set_page_config(page_title="Shipment Delay Risk", layout="centered")
st.title("Shipment Delay Risk")
st.caption("Early warning at order confirmation · DataCo benchmark")

with st.form("shipment", border=True):
    st.subheader("Shipment details")
    left, right = st.columns(2)
    mode = left.selectbox("Shipping mode", ["First Class", "Second Class", "Standard Class", "Same Day"])
    promised = right.number_input("Promised shipping days", 0, 30, 3)
    market = left.selectbox("Market", ["Europe", "LATAM", "Pacific Asia", "USCA", "Africa"])
    region = right.text_input("Order region", "Western Europe", max_chars=48)
    segment = left.selectbox("Customer segment", ["Consumer", "Corporate", "Home Office"])
    hour = right.number_input("Order hour", 0, 23, 13)
    weekday = left.selectbox("Order weekday", range(7), format_func=lambda x:
                             ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")[x])
    submit = st.form_submit_button("Check delay risk", type="primary")

if submit:
    payload = dict(shipping_mode=mode, promised_days=promised, market=market, order_region=region,
                   customer_segment=segment, order_hour=hour, order_weekday=weekday)
    try:
        response = httpx.post(f"{api}/predict", json=payload, timeout=5)
        response.raise_for_status()
        result = response.json()
    except httpx.HTTPError:
        st.error("The prediction service is unavailable. Check that the FastAPI server is running.")
    else:
        with st.container(border=True):
            st.subheader("Send for review" if result["review_recommended"] else "Continue with routine monitoring")
            left, right = st.columns(2)
            left.metric("Model risk score", f"{result['risk_score']:.1%}")
            right.metric("Review threshold", f"{result['threshold']:.1%}")
            st.caption("Scores describe the DataCo benchmark and have not been calibrated on live deliveries.")
