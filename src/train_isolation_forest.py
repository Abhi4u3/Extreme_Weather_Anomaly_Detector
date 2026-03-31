import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
import pickle

RAW_DIR = "data/raw"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

def load_all_history():
    frames = []

    for file in os.listdir(RAW_DIR):
        if file.endswith("_history.csv"):
            path = f"{RAW_DIR}/{file}"
            df = pd.read_csv(path)

            df = df[["temp", "humidity", "pressure", "rain"]]
            df["district"] = file.replace("_history.csv", "")

            frames.append(df)

    final_df = pd.concat(frames, axis=0)
    final_df.dropna(inplace=True)
    return final_df

def train_iforest(df):
    features = ["temp", "humidity", "pressure", "rain"]

    X = df[features].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = IsolationForest(
        n_estimators=300,
        contamination=0.02,
        random_state=42
    )

    model.fit(X_scaled)

    return model, scaler

if __name__ == "__main__":
    print("📌 Loading historical data from all districts...")
    df = load_all_history()
    print("➡️ Data loaded:", df.shape)

    print("📌 Training Isolation Forest model...")
    model, scaler = train_iforest(df)

    pickle.dump(model, open(f"{MODEL_DIR}/iforest_model.pkl", "wb"))
    pickle.dump(scaler, open(f"{MODEL_DIR}/iforest_scaler.pkl", "wb"))

    print("\n✅ Model saved to models/iforest_model.pkl")
    print("✅ Scaler saved to models/iforest_scaler.pkl")
    print("\n🎉 Isolation Forest training completed!")
