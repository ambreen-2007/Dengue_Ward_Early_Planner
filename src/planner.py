import math
import joblib
import pandas as pd

FEATURE_COLS = [
    "cases_lag1", "cases_lag2", "cases_lag3", "cases_lag4",
    "cases_avg4",
    "rain_lag2", "rain_lag3", "rain_lag4",
    "temp_lag2",
    "humidity",
    "week_of_year",
]


def make_features(raw):
    """Raw data se features banata hai (build_features.py wala hi kaam)."""
    df = raw.sort_values(["area", "week_start"]).reset_index(drop=True)
    g = df.groupby("area")

    for lag in [1, 2, 3, 4]:
        df[f"cases_lag{lag}"] = g["cases"].shift(lag)
    df["cases_avg4"] = g["cases"].transform(lambda s: s.shift(1).rolling(4).mean())
    for lag in [2, 3, 4]:
        df[f"rain_lag{lag}"] = g["rainfall"].shift(lag)
    df["temp_lag2"] = g["temperature"].shift(2)
    df["week_of_year"] = df["week_start"].dt.isocalendar().week.astype(int)

    return df.dropna(subset=FEATURE_COLS).reset_index(drop=True)


def get_thresholds(features_file="data/processed/features.csv"):
    """Medium aur High ki hadd (purane data se)."""
    f = pd.read_csv(features_file)
    return f["target_cases_4w"].quantile(0.5), f["target_cases_4w"].quantile(0.75)


def make_plan(predicted, medium, high):
    """Predicted cases dekh kar level aur plan do."""
    beds = math.ceil(predicted * 0.3)  # assumption: 30% cases ko admit karna hoga
    if predicted >= high:
        return "High", beds, "Fogging, extra beds ready, staff alert, IV fluids aur test kits ka stock"
    elif predicted >= medium:
        return "Medium", beds, "Larvae check, awareness campaign, stock check"
    else:
        return "Low", beds, "Routine monitoring"


def plan_for_week(raw, week, model):
    """Ek hafte ke liye har ilaqe ka plan banata hai."""
    feats = make_features(raw)
    rows = feats[feats["week_start"] == pd.Timestamp(week)].copy()
    rows["predicted_cases_4w"] = model.predict(rows[FEATURE_COLS]).round(1)

    medium, high = get_thresholds()
    result = rows["predicted_cases_4w"].apply(lambda p: make_plan(p, medium, high))
    rows["risk"] = [r[0] for r in result]
    rows["beds_needed"] = [r[1] for r in result]
    rows["action"] = [r[2] for r in result]

    return rows[["area", "predicted_cases_4w", "risk", "beds_needed", "action"]]


if __name__ == "__main__":
    raw = pd.read_csv("data/raw/dengue_weekly.csv", parse_dates=["week_start"])
    model = joblib.load("models/dengue_model.pkl")

    # Test ke liye: 2022 ka peak hafta (outbreak)
    week = "2022-08-01"
    plan = plan_for_week(raw, week, model)

    print(f"Hafta: {week} se 4 hafte aage ka plan\n")
    print(plan.to_string(index=False))

    plan.to_csv("results/preparation_plan.csv", index=False)
    print("\nSave ho gaya: results/preparation_plan.csv")