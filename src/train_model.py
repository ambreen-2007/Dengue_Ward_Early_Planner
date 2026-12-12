import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

# 1. Data load karo
df = pd.read_csv("data/processed/features.csv", parse_dates=["week_start"])

# 2. Model ko kaunse columns dikhane hain
feature_cols = [
    "cases_lag1", "cases_lag2", "cases_lag3", "cases_lag4",
    "cases_avg4",
    "rain_lag2", "rain_lag3", "rain_lag4",
    "temp_lag2",
    "humidity",
    "week_of_year",
]

# 3. Train aur test alag karo (time ke hisaab se)
train = df[df["week_start"] < "2023-01-01"]
test = df[df["week_start"] >= "2023-01-01"]

X_train, y_train = train[feature_cols], train["target_cases_4w"]
X_test, y_test = test[feature_cols], test["target_cases_4w"]

print("Train rows:", len(train), "| Test rows:", len(test))

# 4. Model banao aur train karo
model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# 5. Test data par prediction
pred = model.predict(X_test)
mae = mean_absolute_error(y_test, pred)

# 6. Simple comparison: bas pichle 4 hafton ka average de do
baseline_mae = mean_absolute_error(y_test, test["cases_avg4"])

print(f"\nModel ka average error (MAE): {mae:.2f} cases")
print(f"Simple average wala error:    {baseline_mae:.2f} cases")

# 7. Model aur predictions save karo
joblib.dump(model, "models/dengue_model.pkl")

out = test[["week_start", "area", "target_cases_4w"]].copy()
out["predicted"] = pred.round(2)
out.to_csv("results/predictions.csv", index=False)

print("\nModel save: models/dengue_model.pkl")
print("Predictions save: results/predictions.csv")