"""Optional Streamlit UI for the Zomato Order Intelligence Platform (bonus; not part of the graded brief).

The UI loads no models: every answer comes from the running FastAPI service, so it shows exactly what the API serves.
Run from the repository root, in two terminals:
    uvicorn app.main:app --host 127.0.0.1 --port 8000
    streamlit run ui/app.py
"""
from datetime import datetime

import httpx
import streamlit as st

CITIES = ["Mumbai", "Pune", "Bengaluru", "Delhi", "Hyderabad"]
WEATHER = ["clear", "rain", "heavy_rain"]
PAYMENT = ["upi", "card", "cod", "wallet"]

st.set_page_config(page_title="Zomato Order Intelligence", layout="wide")
st.title("Zomato Order Intelligence Platform")
st.caption("Fictional data from the course generator. Every result below comes from the local FastAPI service.")

with st.sidebar:
    st.header("Service")
    api = st.text_input("API address", "http://127.0.0.1:8000").rstrip("/")
    try:
        health = httpx.get(f"{api}/health", timeout=5).json()
        info = httpx.get(f"{api}/info", timeout=5).json()
        st.success(f"API status: {health['status']}")
        st.write(f"ETA model: {info['eta_model']['name']} ({info['eta_model']['version']})")
        st.write(f"Cancel model: {info['cancel_model']['name']} ({info['cancel_model']['version']}), "
                 f"threshold {info['cancel_model']['threshold']}")
    except httpx.HTTPError:
        st.error("API not reachable. Start it with: uvicorn app.main:app --host 127.0.0.1 --port 8000")
        st.stop()
    st.header("Oversight")
    call_from = st.number_input("Human support call from probability", 0.0, 1.0, 0.85, 0.01,
                                help="High-band edge from the oversight table in the Part E report")


def call(path, body):
    """POST to the API; returns (json, None) or (None, error message)."""
    try:
        r = httpx.post(f"{api}{path}", json=body, timeout=120)
    except httpx.HTTPError as exc:
        return None, f"Request failed: {exc}"
    if r.status_code == 422:
        return None, "Invalid input: " + "; ".join(f"{e['loc'][-1]}: {e['msg']}" for e in r.json()["detail"])
    if r.status_code != 200:
        return None, f"API returned {r.status_code}"
    return r.json(), None


def order_form(key):
    """The ten raw order fields, as the API's Pydantic model expects them."""
    c1, c2, c3 = st.columns(3)
    with c1:
        restaurant_id = st.number_input("Restaurant ID", 1, 10_000, 61, key=f"{key}_rid")
        city = st.selectbox("City", CITIES, key=f"{key}_city")
        day = st.date_input("Order date", datetime(2026, 1, 22), key=f"{key}_day")
        clock = st.time_input("Order time", datetime(2026, 1, 22, 19, 30).time(), key=f"{key}_time")
    with c2:
        items = st.number_input("Items", 1, 100, 3, key=f"{key}_items")
        value = st.number_input("Order value (INR)", 1.0, 100_000.0, 566.0, key=f"{key}_value")
        distance = st.number_input("Distance (km)", 0.0, 100.0, 3.6, 0.1, key=f"{key}_dist")
    with c3:
        rider_load = st.number_input("Rider load (open orders per rider)", 0.0, 50.0, 1.0, 1.0, key=f"{key}_load")
        weather = st.selectbox("Weather", WEATHER, key=f"{key}_weather")
        payment = st.selectbox("Payment mode", PAYMENT, key=f"{key}_pay")
        promo = st.checkbox("Promo code used", key=f"{key}_promo")
    return {"restaurant_id": int(restaurant_id), "order_ts": datetime.combine(day, clock).isoformat(sep=" "),
            "city": city, "items": int(items), "order_value_inr": float(value), "distance_km": float(distance),
            "rider_load": float(rider_load), "weather": weather, "payment_mode": payment, "promo_used": int(promo)}


tab_eta, tab_cancel, tab_support = st.tabs(["Delivery time (ETA)", "Cancellation risk", "Support assistant"])

with tab_eta:
    st.subheader("Predicted delivery time")
    body = order_form("eta")
    if st.button("Predict ETA", type="primary"):
        res, err = call("/predict/eta", body)
        if err:
            st.error(err)
        else:
            st.metric("Estimated delivery time", f"{res['eta_minutes']:.1f} min")
            st.caption(f"Model version {res['model_version']}. Longer trips are less certain: treat the estimate "
                       f"as a guide, especially above 10 km or in heavy rain.")

with tab_cancel:
    st.subheader("Cancellation risk and suggested action")
    body = order_form("cancel")
    if st.button("Score cancellation risk", type="primary"):
        res, err = call("/predict/cancel-risk", body)
        if err:
            st.error(err)
        else:
            p, t = res["cancel_probability"], res["threshold"]
            if p >= call_from:
                band, action = "high", "Human support call"
            elif p >= t:
                band, action = "medium", "Proactive confirmation message"
            else:
                band, action = "low", "No action"
            c1, c2, c3 = st.columns(3)
            c1.metric("Risk score", f"{p:.3f}")
            c2.metric("Flag at threshold", f"{res['flag']} (threshold {t})")
            c3.metric("Band", band)
            (st.warning if band != "low" else st.info)(f"Suggested action: **{action}**. The model never acts alone; "
                                                       f"a person decides.")
            st.caption(f"Model version {res['model_version']}.")

with tab_support:
    st.subheader("Ask the policy assistant")
    st.caption("Answers come only from the help-centre policies. Questions outside them are refused, and "
               "injection attempts are blocked. The first question loads the language model and can take a minute.")
    question = st.text_input("Your question", "How long does a refund take after a cancellation?")
    if st.button("Ask", type="primary") and question.strip():
        with st.spinner("Thinking..."):
            res, err = call("/support/ask", {"message": question})
        if err:
            st.error(err)
        else:
            (st.warning if res["refused"] else st.success)(res["answer"])
            st.write("**Refused:**", res["refused"], " **Sources:**", ", ".join(res["sources"]) or "none")
            with st.expander("Guardrail decisions"):
                st.json(res["guardrails"])