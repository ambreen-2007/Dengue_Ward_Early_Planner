import sys
from pathlib import Path

# Add the project root to the path so that src can be imported
ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

import joblib
import pandas as pd
import streamlit as st

from src.planner import plan_for_week

st.set_page_config(page_title="Dengue Ward Early Planner", layout="wide")
st.title("Dengue Ward Early Planner")
st.write("Forecasts dengue risk for each area 4 weeks ahead using past cases and weather, and gives a preparation plan.")


@st.cache_resource
def load_model():
    return joblib.load(ROOT / "models" / "dengue_model.pkl")


model = load_model()

# ---------- Sidebar: data ----------
st.sidebar.header("Data")
uploaded = st.sidebar.file_uploader("Upload a new weekly CSV (optional)", type="csv")

if uploaded is not None:
    raw = pd.read_csv(uploaded, parse_dates=["week_start"])
    st.sidebar.success("Using uploaded data")
else:
    raw = pd.read_csv(ROOT / "data" / "raw" / "dengue_weekly.csv", parse_dates=["week_start"])
    st.sidebar.info("Using default data")

# ---------- Choose week ----------
weeks = sorted(raw["week_start"].unique())
default_index = len(weeks) - 1  # latest week
week = st.sidebar.selectbox(
    "Select week",
    weeks,
    index=default_index,
    format_func=lambda w: str(pd.Timestamp(w).date()),
)

# ---------- Plan ----------
plan = plan_for_week(raw, week, model)

st.subheader(f"Plan: next 4 weeks from {pd.Timestamp(week).date()}")

c1, c2, c3 = st.columns(3)
c1.metric("High risk areas", int((plan["risk"] == "High").sum()))
c2.metric("Medium risk areas", int((plan["risk"] == "Medium").sum()))
c3.metric("Total beds needed", int(plan["beds_needed"].sum()))

st.dataframe(plan, use_container_width=True, hide_index=True)

# ---------- Graph ----------
st.subheader("Cases by area")
area = st.selectbox("Select area", sorted(raw["area"].unique()))
one = raw[raw["area"] == area].set_index("week_start")["cases"]
st.line_chart(one)

# ---------- Error report ----------
st.subheader("Model error (outbreak and quiet periods separately)")
report_file = ROOT / "results" / "error_report.csv"
if report_file.exists():
    st.dataframe(pd.read_csv(report_file), hide_index=True)
    st.caption("MAE = mean absolute error (in cases). Lower is better.")
else:
    st.warning("Run python src/evaluate.py first.")