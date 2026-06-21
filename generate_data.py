import pandas as pd
import numpy as np
np.random.seed(42)
data = []
for _ in range(500):
    age = np.random.randint(30, 85)
    hr = np.random.randint(60, 140)
    temp = round(np.random.uniform(36.0, 40.5), 1)
    bp = np.random.randint(75, 130)
    oxy = np.random.randint(85, 100)
    wbc = np.random.randint(4000, 20000)
    if (temp > 38 and hr > 100 and bp < 95) or (wbc > 15000 and oxy < 92):
        sepsis = 1
    else:
        sepsis = 0
    data.append([age, hr, temp, bp, oxy, wbc, sepsis])
df = pd.DataFrame(data, columns=[
    "age", "heart_rate", "temperature", "bp", "oxygen", "wbc", "sepsis"
])
df = df.drop_duplicates()
df.to_csv("sepsis_500.csv", index=False)
print("✅ Dataset created successfully with", len(df), "rows!")