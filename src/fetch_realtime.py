import os
import requests
import pandas as pd
from datetime import datetime
from districts import districts

LIVE_DIR = "data/live"
os.makedirs(LIVE_DIR, exist_ok=True)

def get_realtime(lat, lon):
    url = "https://api.open-meteo.com/v1/forecast"
    
    params = {
        "latitude": lat,
        "longitude": lon,
        "current": ["temperature_2m", "relativehumidity_2m", "precipitation", "pressure_msl", "wind_speed_10m"]
    }

    res = requests.get(url, params=params)
    data = res.json()

    current = data.get("current", {})

    return {
        "time": current.get("time"),
        "temp": current.get("temperature_2m"),
        "humidity": current.get("relativehumidity_2m"),
        "rain": current.get("precipitation"),
        "pressure": current.get("pressure_msl"),
        "wind_speed": current.get("wind_speed_10m")
    }

def fetch_all_realtime():
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    master_list = []

    print("\n🌍 Fetching REAL-TIME weather for Kerala (14 districts)\n")

    for name, (lat, lon) in districts.items():
        try:
            print(f"📌 Fetching: {name}")

            data = get_realtime(lat, lon)
            data["district"] = name

            master_list.append(data)

            print(f"   ✔ Temp: {data['temp']}°C | Rain: {data['rain']} mm")

        except Exception as e:
            print(f"❌ Failed for {name}: {e}")

    df = pd.DataFrame(master_list)
    save_path = f"{LIVE_DIR}/live_{timestamp}.csv"
    df.to_csv(save_path, index=False)

    print("\n✅ Live weather saved to:", save_path)

if __name__ == "__main__":
    fetch_all_realtime()
