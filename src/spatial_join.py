from pathlib import Path
import numpy as np
import pandas as pd

houses_path = Path("data/processed/cleaned_houses.csv")
quakes_path = Path("data/scrapped/earthquakes_raw.csv")

houses_df = pd.read_csv(houses_path)
quakes_df = pd.read_csv(quakes_path)

print("Houses shape:", houses_df.shape)
print("Houses columns:", list(houses_df.columns))
print("-" * 40)
print("Quakes shape:", quakes_df.shape)
print("Quakes columns:", list(quakes_df.columns))
quakes_df = quakes_df.dropna(subset=["lat", "lon", "mag"]).copy()
quakes_df["lat"] = pd.to_numeric(quakes_df["lat"], errors="coerce")
quakes_df["lon"] = pd.to_numeric(quakes_df["lon"], errors="coerce")
quakes_df["mag"] = pd.to_numeric(quakes_df["mag"], errors="coerce")
quakes_df = quakes_df.dropna(subset=["lat", "lon", "mag"]).reset_index(drop=True)

def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    lat1_r = np.radians(lat1)
    lon1_r = np.radians(lon1)
    lat2_r = np.radians(lat2)
    lon2_r = np.radians(lon2)

    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r

    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * (np.sin(dlon / 2.0) ** 2)
    c = 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    return r * c
house_lats = houses_df["lat"].to_numpy(dtype=float)[:, None]
house_lons = houses_df["long"].to_numpy(dtype=float)[:, None]

quake_lats = quakes_df["lat"].to_numpy(dtype=float)[None, :]
quake_lons = quakes_df["lon"].to_numpy(dtype=float)[None, :]
quake_mags = quakes_df["mag"].to_numpy(dtype=float)[None, :]

# مصفوفة مسافات (عدد البيوت × عدد الزلازل) بالكيلومتر
dist_matrix = haversine_km(house_lats, house_lons, quake_lats, quake_lons)

nearest_idx = np.argmin(dist_matrix, axis=1)
houses_df["nearest_quake_km"] = dist_matrix[np.arange(len(houses_df)), nearest_idx]
houses_df["nearest_quake_mag"] = quake_mags[0, nearest_idx]

within_100 = dist_matrix <= 100.0
houses_df["quakes_within_100km"] = within_100.sum(axis=1)

mags_within_100 = np.where(within_100, quake_mags, 0.0)
houses_df["max_mag_within_100km"] = mags_within_100.max(axis=1)

output_path = Path("data/processed/houses_with_quakes.csv")
houses_df.to_csv(output_path, index=False)

print("Saved successfully:", output_path)
print("New shape:", houses_df.shape)
print(houses_df[["id", "price", "nearest_quake_km", "nearest_quake_mag", "quakes_within_100km", "max_mag_within_100km"]].head())
