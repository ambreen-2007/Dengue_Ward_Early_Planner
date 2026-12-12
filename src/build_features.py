import pandas as pd

# 1. Data load karo
df = pd.read_csv("data/raw/dengue_weekly.csv", parse_dates=["week_start"])

# 2. Ilaqe aur date ke hisaab se sort karo
df = df.sort_values(["area", "week_start"]).reset_index(drop=True)

# 3. Har ilaqe ko alag rakhne ke liye group
g = df.groupby("area")

# 4. Pichle hafton ke cases
for lag in [1, 2, 3, 4]:
    df[f"cases_lag{lag}"] = g["cases"].shift(lag)

# 5. Pichle 4 hafton ka average (aaj ka hafta shamil nahi)
df["cases_avg4"] = g["cases"].transform(lambda s: s.shift(1).rolling(4).mean())

# 6. Pichli baarish aur temperature
for lag in [2, 3, 4]:
    df[f"rain_lag{lag}"] = g["rainfall"].shift(lag)
df["temp_lag2"] = g["temperature"].shift(2)

# 7. Saal ka hafta
df["week_of_year"] = df["week_start"].dt.isocalendar().week.astype(int)

# 8. Target: 4 hafte baad ke cases
df["target_cases_4w"] = g["cases"].shift(-4)

# 9. Jin rows mein khali jagah hai (shuru aur aakhir ke hafte) hata do
df = df.dropna().reset_index(drop=True)

# 10. Save karo
df.to_csv("data/processed/features.csv", index=False)

print("Features ban gaye!")
print(df.shape)
print(df.columns.tolist())
print(df.head())