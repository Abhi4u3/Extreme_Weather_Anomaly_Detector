import requests
import pandas as pd
from districts import districts

def get_history(lat, lon, start="2022-01-01", end="2024-12-31"):
    url = f"https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start,
        "end_date": end,
        "hourly": ["temperature_2m", "precipitation", "relativehumidity_2m", "pressure_msl"]
    }

    res = requests.get(url, params=params)
    data = res.json()

    df = pd.DataFrame({
        "time": data["hourly"]["time"],
        "temp": data["hourly"]["temperature_2m"],
        "rain": data["hourly"]["precipitation"],
        "humidity": data["hourly"]["relativehumidity_2m"],
        "pressure": data["hourly"]["pressure_msl"],
    })

    return df

if __name__ == "__main__":
    name = "Ernakulam"
    lat, lon = districts[name]
    df = get_history(lat, lon)
    df.to_csv(f"{name}_history.csv", index=False)
    print("Saved:", f"{name}_history.csv")
