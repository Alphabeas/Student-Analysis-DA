import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv("studentVle.csv")

# sort chronologically per student
df = df.sort_values(["id_student", "date"])

# create time gap between interactions
df["time_gap"] = df.groupby("id_student")["date"].diff().fillna(0)

# rolling click average (behavior trend)
df["click_rate"] = df.groupby("id_student")["sum_click"].rolling(3).mean().reset_index(0,drop=True)

# interaction variance
df["click_variance"] = df.groupby("id_student")["sum_click"].rolling(3).var().reset_index(0,drop=True)

# ATTENTION LABEL (Hybrid Rule — BEST)
df["low_attention"] = np.where(
    (df["time_gap"] > 5) | 
    (df["click_rate"] < 2) |
    (df["click_variance"] < 1),
    1, 0
)

print(df.head())
print(df["low_attention"].value_counts())
