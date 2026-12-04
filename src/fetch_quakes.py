import json 
import urllib.request 
import pandas as pd 
from pathlib import Path 
url = (
    "https://earthquake.usgs.gov/fdsnws/event/1/query?"
    "format=geojson&"
    "minlatitude=47.2&maxlatitude=47.8&"
    "minlongitude=-123.0&maxlongitude=-121.0"
)
def get_earthquakes_data(url):
  with urllib.request.urlopen(url) as response:
    return json.loads(response.read().decode("utf-8"))
data = get_earthquakes_data(url)
earthquake_rows = []
for feature in data["features"]:
  props = feature.get("properties")
  geom = feature.get("geometry")
  coords = geom.get("coordinates")
  earthquake_rows.append({
      "earthquake_id": feature.get("id"),
      "mag": props.get("mag"),
      "place": props.get("place"),
      "time_ms": props.get("time"),
      "lon": coords[0],
      "lat": coords[1],
      "depth_km": coords[2]
  })
earthquake_df = pd.DataFrame(earthquake_rows)
print(earthquake_df.head())
output_path = Path("data/scrapped/earthquakes_raw.csv")
output_path.parent.mkdir(parents=True, exist_ok=True)
earthquake_df.to_csv(output_path, index=False)