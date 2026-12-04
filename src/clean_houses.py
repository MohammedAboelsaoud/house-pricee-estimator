from pathlib import Path
import pandas as pd

houses_path = Path("data/raw/raw_kc_house_data.csv")
df = pd.read_csv(houses_path)

print("Shape:", df.shape)
print(df.head()) 

df["date"] = pd.to_datetime(df["date"])
print(df["date"].dtype, df["date"].isna().sum())

df = df.dropna(subset=["id", "date", "price", "lat", "long"])
df = df[df["price"] > 0]
df = df.drop_duplicates().reset_index(drop=True)

output_path = Path("data/processed/cleaned_houses.csv")
output_path.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(output_path, index=False)
print("Cleaned shape:", df.shape)