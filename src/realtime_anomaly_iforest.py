import os
import pickle
import pandas as pd
import numpy as np
from districts import districts
from datetime import datetime

LIVE_DIR = "data/live"
RAW_DIR = "data/raw"
OUT_DIR = "data/processed"
MODEL_DIR = "models"

os.makedirs(OUT_DIR, exist_ok=True)

model = pickle.load(open(f"{MODEL_DIR}/iforest_model.pkl", "rb"))
scaler = pickle.load(open(f"{MODEL_DIR}/iforest_scaler.pkl", "rb"))

def load_latest_live():
    files = sorted(os.listdir(LIVE_DIR))
    latest = files[-1]
    path = f"{LIVE_DIR}/{latest}"
    print(f"\n📌 Using latest live file: {latest}")
    return pd.read_csv(path)

def detect_iforest(df_live):
    results = []

    for i, row in df_live.iterrows():
        district = row["district"]

        features = np.array([[ 
            row["temp"],
            row["humidity"],
            row["pressure"],
            row["rain"]
        ]])

        scaled = scaler.transform(features)

        pred = model.predict(scaled)[0]
        score = model.decision_function(scaled)[0]
        results.append({
            "district": district,
            "temp": row["temp"],
            "humidity": row["humidity"],
            "pressure": row["pressure"],
            "rain": row["rain"],
            "timestamp": row["time"],
            "ml_anomaly": (pred == -1),
            "ml_score": round(float(score), 4)
        })

        print(f"📌 {district}:  Temp={row['temp']}°C  | ML Anomaly={pred==-1} | Score={score:.4f}")

    return pd.DataFrame(results)

def save_results(df):
    out_path = f"{OUT_DIR}/live_anomalies_iforest.csv"
    df.to_csv(out_path, index=False)
    print(f"\n✅ ML anomaly results saved to {out_path}")

if __name__ == "__main__":
    live_df = load_latest_live()
    result_df = detect_iforest(live_df)
    save_results(result_df)
    print("\n🎉 Isolation Forest real-time detection complete!\n")
