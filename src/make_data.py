import numpy as np
import pandas as pd

np.random.seed(42)  # har baar same data bane

# 6 ilaqay, har ilaqe ka apna "size" (bara ilaqa = zyada cases)
areas = {
    "G-9": 1.0,
    "F-10": 0.8,
    "I-8": 1.2,
    "Bhara Kahu": 1.5,
    "Tarnol": 1.3,
    "Rawat": 1.1,
}

# 2019 se 2024 tak har Monday (weekly data)
weeks = pd.date_range("2019-01-07", "2024-12-30", freq="W-MON")

rows = []
for area, scale in areas.items():
    for week in weeks:
        woy = week.isocalendar()[1]  # saal ka kaunsa hafta (1 se 52)

        # Monsoon July-August mein hoti hai (hafta 30 ke aas paas)
        monsoon = np.exp(-((woy - 30) ** 2) / (2 * 5 ** 2))

        # Mausam
        temperature = 22 + 10 * np.sin(2 * np.pi * (woy - 15) / 52) + np.random.normal(0, 1.5)
        rainfall = 120 * monsoon * np.random.uniform(0.4, 1.4) + np.random.uniform(0, 5)
        humidity = 40 + 35 * monsoon + np.random.normal(0, 3)

        rows.append([week, area, scale, temperature, rainfall, humidity])

df = pd.DataFrame(
    rows, columns=["week_start", "area", "scale", "temperature", "rainfall", "humidity"]
)

# Cases: baarish ke 3 hafte baad cases barhte hain
df = df.sort_values(["area", "week_start"]).reset_index(drop=True)
df["rain_lag3"] = df.groupby("area")["rainfall"].shift(3).fillna(0)

# 2022 mein outbreak (cases 2.5 guna zyada)
outbreak = np.where(df["week_start"].dt.year == 2022, 2.5, 1.0)

lam = df["scale"] * (1 + 0.06 * df["rain_lag3"] + 0.4 * np.maximum(df["temperature"] - 25, 0)) * outbreak
df["cases"] = np.random.poisson(lam)

# Zaroori columns rakho aur save karo
df = df[["week_start", "area", "cases", "temperature", "rainfall", "humidity"]].round(2)
df.to_csv("data/raw/dengue_weekly.csv", index=False)

print("Data ban gaya!")
print(df.shape)
print(df.head())