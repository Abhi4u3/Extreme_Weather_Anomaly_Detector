import os
import pandas as pd
import numpy as np
from datetime import datetime
from districts import districts

RAW_DIR = "data/raw"
LIVE_DIR = "data/live"
OUT_DIR = "data/processed"

os.makedirs(OUT_DIR, exist_ok=True)

def zscore_anomaly(history_df, live_value, column, window=24, z_thresh=3.0):
    """Return True/False & z-score for a single live value"""
    hist = history_df[column].tail(window)

    mean = hist.mean()
    std = hist.std()

    if std == 0 or np.isnan(std):
        return False, 0

    z = (live_value - mean) / std
    return abs(z) > z_thresh, z

def detect_realtime_anomalies():
    # 1️⃣ Get latest live file
    files = sorted(os.listdir(LIVE_DIR))
    latest_file = files[-1]
    live_path = f"{LIVE_DIR}/{latest_file}"

    print(f"\n🔍 Checking LIVE anomalies from {latest_file}")

    live_df = pd.read_csv(live_path)

    anomaly_records = []

    for idx, row in live_df.iterrows():
        district = row["district"]
        live_temp = row["temp"]
        live_rain = row["rain"]
        live_humidity = row["humidity"]
        live_pressure = row["pressure"]

        print(f"\n📌 District: {district}")

        hist_path = f"{RAW_DIR}/{district}_history.csv"
        hist_df = pd.read_csv(hist_path)

        temp_anomaly, temp_z = zscore_anomaly(hist_df, live_temp, "temp")

        hum_anomaly, hum_z = zscore_anomaly(hist_df, live_humidity, "humidity")

        pres_anomaly, pres_z = zscore_anomaly(hist_df, live_pressure, "pressure")

        rain_anomaly = live_rain > (hist_df["rain"].mean() + 3 * hist_df["rain"].std())
        rain_z = 0

        print(f"   🌡 Temp: {live_temp}°C | Z = {round(temp_z,2)} | Anomaly = {temp_anomaly}")
        print(f"   💧 Humidity: {live_humidity}% | Z = {round(hum_z,2)} | Anomaly = {hum_anomaly}")
        print(f"   🌪 Pressure: {live_pressure} hPa | Z = {round(pres_z,2)} | Anomaly = {pres_anomaly}")
        print(f"   🌧 Rain: {live_rain} mm | Anomaly = {rain_anomaly}")

        anomaly_records.append({
            "district": district,
            "temp": live_temp,
            "humidity": live_humidity,
            "pressure": live_pressure,
            "rain": live_rain,
            "temp_anomaly": temp_anomaly,
            "humidity_anomaly": hum_anomaly,
            "pressure_anomaly": pres_anomaly,
            "rain_anomaly": rain_anomaly,
            "timestamp": row["time"]
        })

    out_df = pd.DataFrame(anomaly_records)
    out_path = f"{OUT_DIR}/live_anomalies.csv"
    out_df.to_csv(out_path, index=False)

    print("\n✅ Saved live anomaly results to:", out_path)
    print("\n🎉 Real-time anomaly detection completed!\n")


if __name__ == "__main__":
    detect_realtime_anomalies()
