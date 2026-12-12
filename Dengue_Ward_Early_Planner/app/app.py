import sys
from pathlib import Path

# Project ka main folder path mein daalo, taake src import ho sake
ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

import joblib
import pandas as pd
import streamlit as st

from src.planner import plan_for_week

st.set_page_config(page_title="Dengue Ward Early Planner", layout="wide")
st.title("Dengue Ward Early Planner")
st.write("Pichle cases aur mausam dekh kar agle 4 hafton ka dengue risk aur preparation plan.")


@st.cache_resource
def load_model():
    return joblib.load(ROOT / "models" / "dengue_model.pkl")


model = load_model()

# ---------- Sidebar: data ----------
st.sidebar.header("Data")
uploaded = st.sidebar.file_uploader("Nayi weekly CSV upload karo (optional)", type="csv")

if uploaded is not None:
    raw = pd.read_csv(uploaded, parse_dates=["week_start"])
    st.sidebar.success("Uploaded data use ho raha hai")
else:
    raw = pd.read_csv(ROOT / "data" / "raw" / "dengue_weekly.csv", parse_dates=["week_start"])
    st.sidebar.info("Default data use ho raha hai")

# ---------- Hafta chuno ----------
weeks = sorted(raw["week_start"].unique())
default_index = len(weeks) - 1  # sab se naya hafta
week = st.sidebar.selectbox(
    "Hafta chuno",
    weeks,
    index=default_index,
    format_func=lambda w: str(pd.Timestamp(w).date()),
)

# ---------- Plan ----------
plan = plan_for_week(raw, week, model)

st.subheader(f"Plan: {pd.Timestamp(week).date()} se agle 4 hafte")

c1, c2, c3 = st.columns(3)
c1.metric("High risk ilaqay", int((plan["risk"] == "High").sum()))
c2.metric("Medium risk ilaqay", int((plan["risk"] == "Medium").sum()))
c3.metric("Total beds chahiye", int(plan["beds_needed"].sum()))

st.dataframe(plan, use_container_width=True, hide_index=True)

# ---------- Graph ----------
st.subheader("Ilaqe ke cases")
area = st.selectbox("Ilaqa chuno", sorted(raw["area"].unique()))
one = raw[raw["area"] == area].set_index("week_start")["cases"]
st.line_chart(one)

# ---------- Error report ----------
st.subheader("Model ka error (outbreak aur quiet alag)")
report_file = ROOT / "results" / "error_report.csv"
if report_file.exists():
    st.dataframe(pd.read_csv(report_file), hide_index=True)
    st.caption("MAE = average farq (cases mein). Kam hona behtar hai.")
else:
    st.warning("Pehle python src/evaluate.py chalao.")