import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Appointment No-Show Risk", page_icon="🏥")

bundle = joblib.load("no_show_model.pkl")
model, classes, features = bundle["model"], bundle["classes"], bundle["features"]
with open("app_info.json") as f:
    info = json.load(f)

NO_SHOW = classes.index("No-Show")
LOW, HIGH = info.get("thresholds", [0.40, 0.55])   # set from validation data in the notebook
GROUP_RATES = info.get("group_rates", {})          # share of real no-shows per group (test data)
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]


def build_features(df):
    """Turn the simple answers into the columns the model was trained on."""
    out = pd.DataFrame(index=df.index)
    month = df["appointment_month"].astype(int)
    out["booking_lead_days"] = df["booking_lead_days"]
    out["previous_no_shows"] = df["previous_no_shows"]
    out["previous_attended"] = df["previous_appointments"] - df["previous_no_shows"]
    out["previous_no_show_rate"] = np.where(
        df["previous_appointments"] > 0,
        df["previous_no_shows"] / df["previous_appointments"].replace(0, 1), 0)
    out["appointment_month_sin"] = np.sin(2 * np.pi * month / 12)
    out["appointment_month_cos"] = np.cos(2 * np.pi * month / 12)
    out["age"] = df["age"]
    out["distance_to_clinic_km"] = df["distance_to_clinic_km"]
    out["gender"] = df["gender"]
    out["appointment_day"] = df["appointment_day"]
    return out[features]


def risk_group(p):
    return "Lower" if p < LOW else ("Moderate" if p < HIGH else "Higher")


st.title("Appointment No-Show Risk")
single, batch = st.tabs(["One appointment", "Many appointments (staff)"])

with single:
    st.write("Enter the appointment details to estimate the chance of a missed appointment.")
    age = st.number_input("Age", 1, 110, 35)
    gender = st.selectbox("Gender", info["gender"])
    day = st.selectbox("Day of the appointment", info["appointment_day"])
    month = st.selectbox("Month of the appointment", MONTHS)
    lead = st.number_input("Days between booking and appointment", 0, 365, 14)
    prev = st.number_input("Previous appointments at this clinic", 0, 100, 0)
    prev_ns = st.number_input("Of those, how many were missed", 0, int(prev), 0)
    dist = st.number_input("Distance to the clinic (km)", 0.0, 300.0, 9.0)

    if st.button("Estimate risk"):
        row = pd.DataFrame([{
            "age": age, "gender": gender, "appointment_day": day,
            "appointment_month": MONTHS.index(month) + 1,
            "booking_lead_days": lead, "previous_appointments": prev,
            "previous_no_shows": prev_ns, "distance_to_clinic_km": dist}])
        p = model.predict_proba(build_features(row))[0][NO_SHOW]
        group = risk_group(p)
        st.metric("Estimated no-show chance", f"{p:.0%}")
        {"Lower": st.success, "Moderate": st.warning, "Higher": st.error}[group](
            f"{group} risk group")
        if group in GROUP_RATES:
            st.write(f"In our test data, about {GROUP_RATES[group]:.0%} of patients in this "
                     "group missed their appointment.")
        if group != "Lower":
            st.write("Suggestion: send a reminder close to the date and confirm attendance.")
        st.caption("A planning aid based on past appointment patterns, not a certainty.")

with batch:
    st.write("Upload a CSV with these columns: age, gender, appointment_day, "
             "appointment_month (1-12), booking_lead_days, previous_appointments, "
             "previous_no_shows, distance_to_clinic_km.")
    file = st.file_uploader("CSV file", type="csv")
    if file is not None:
        data = pd.read_csv(file)
        needed = ["age", "gender", "appointment_day", "appointment_month",
                  "booking_lead_days", "previous_appointments",
                  "previous_no_shows", "distance_to_clinic_km"]
        missing = [c for c in needed if c not in data.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
        else:
            data["no_show_risk"] = model.predict_proba(build_features(data))[:, NO_SHOW]
            data["risk_group"] = data["no_show_risk"].apply(risk_group)
            data = data.sort_values("no_show_risk", ascending=False)
            st.dataframe(data)
            st.download_button("Download results", data.to_csv(index=False),
                               "no_show_risk.csv", "text/csv")
