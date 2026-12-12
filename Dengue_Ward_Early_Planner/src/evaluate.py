import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error

# 1. Predictions aur poora data load karo
pred = pd.read_csv("results/predictions.csv", parse_dates=["week_start"])
full = pd.read_csv("data/processed/features.csv")

# 2. Outbreak ki hadd: poore data ke top 25% cases
threshold = full["target_cases_4w"].quantile(0.75)
print(f"Outbreak ki hadd: {threshold:.0f} ya zyada cases\n")

# 3. Har hafte ko outbreak ya quiet ka label do
pred["period"] = pred["target_cases_4w"].apply(
    lambda x: "Outbreak" if x >= threshold else "Quiet"
)

# 4. Dono ka error alag alag nikalo
rows = []
for name, part in pred.groupby("period"):
    mae = mean_absolute_error(part["target_cases_4w"], part["predicted"])
    rows.append([name, len(part), round(mae, 2)])

report = pd.DataFrame(rows, columns=["Period", "Weeks", "MAE"])

# 5. Sab ka milaa kar error
all_mae = mean_absolute_error(pred["target_cases_4w"], pred["predicted"])
report.loc[len(report)] = ["Overall", len(pred), round(all_mae, 2)]

print(report)
report.to_csv("results/error_report.csv", index=False)

# 6. Graph: asli vs predicted (ek ilaqa)
one = pred[pred["area"] == "G-9"]
plt.figure(figsize=(10, 4))
plt.plot(one["week_start"], one["target_cases_4w"], label="Actual")
plt.plot(one["week_start"], one["predicted"], label="Predicted")
plt.title("G-9: Actual vs Predicted (4 weeks ahead)")
plt.xlabel("Week")
plt.ylabel("Cases")
plt.legend()
plt.tight_layout()
plt.savefig("results/actual_vs_predicted.png")

print("\nSave ho gaya: results/error_report.csv aur results/actual_vs_predicted.png")