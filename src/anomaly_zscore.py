import pandas as pd
import numpy as np
import os

RAW_DIR = "data/raw"
OUT_DIR = "data/processed"

os.makedirs(OUT_DIR, exist_ok=True)

def detect_anomalies(df, column, window=24, z_thresh=3.0):
    df = df.copy()

    df["rolling_mean"] = df[column].rolling(window=window).mean()
    df["rolling_std"]  = df[column].rolling(window=window).std()

    df["z_score"] = (df[column] - df["rolling_mean"]) / df["rolling_std"]

    df["anomaly"] = df["z_score"].abs() > z_thresh

    return df

def process_all():
    files = os.listdir(RAW_DIR)

    for file in files:
        if not file.endswith(".csv"):
            continue
        
        district_name = file.replace("_history.csv", "")
        print(f"\n🔍 Processing {district_name}...")

        df = pd.read_csv(f"{RAW_DIR}/{file}")

        df_temp = detect_anomalies(df, "temp", window=24, z_thresh=3.0)

        save_path = f"{OUT_DIR}/{district_name}_anomaly.csv"
        df_temp.to_csv(save_path, index=False)

        print(f"✅ Saved anomaly file: {save_path}")

if __name__ == "__main__":
    process_all()
