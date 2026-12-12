import pandas as pd
import matplotlib.pyplot as plt

# 1. Data load karo
df = pd.read_csv("data/raw/dengue_weekly.csv", parse_dates=["week_start"])

# 2. Basic info
print("Shape:", df.shape)
print("\nColumns aur types:")
print(df.dtypes)

print("\nMissing values:")
print(df.isnull().sum())

print("\nStatistics:")
print(df.describe().round(2))

print("\nIlaqay:", df["area"].unique())

# 3. Graph: har saal ke total cases
df["year"] = df["week_start"].dt.year
yearly = df.groupby("year")["cases"].sum()
print("\nSaal ke hisaab se total cases:")
print(yearly)

# 4. Graph: ek ilaqe ke cases time ke saath
one_area = df[df["area"] == "G-9"]
plt.figure(figsize=(10, 4))
plt.plot(one_area["week_start"], one_area["cases"])
plt.title("G-9: Weekly Dengue Cases")
plt.xlabel("Week")
plt.ylabel("Cases")
plt.tight_layout()
plt.savefig("results/cases_g9.png")
print("\nGraph save ho gaya: results/cases_g9.png")