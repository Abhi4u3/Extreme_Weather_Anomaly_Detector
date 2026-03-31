import os
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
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

            df = df.rename(columns={
                "time": "date",
                "rhum": "humidity",
                "pres": "pressure",
                "prcp": "rain"
            })

            df = df[["date", "temp", "humidity", "pressure", "rain"]]
            df["district"] = file.replace("_history.csv", "")

            df["temp_tomorrow"] = df["temp"].shift(-1)
            df["humidity_tomorrow"] = df["humidity"].shift(-1)
            df["pressure_tomorrow"] = df["pressure"].shift(-1)
            df["rain_tomorrow"] = df["rain"].shift(-1)

            df.dropna(inplace=True)
            frames.append(df)

    return pd.concat(frames, axis=0)


if __name__ == "__main__":
    print("📌 Loading historical data...")
    df = load_all_history()
    print("➡️ Dataset shape:", df.shape)

    features = ["temp", "humidity", "pressure", "rain"]
    targets = ["temp_tomorrow", "humidity_tomorrow", "pressure_tomorrow", "rain_tomorrow"]

    X = df[features]
    y = df[targets]

    print("📌 Training Random Forest model...")
    model = RandomForestRegressor(
        n_estimators=300,
        random_state=42
    )

    model.fit(X, y)

    pickle.dump(model, open(f"{MODEL_DIR}/weather_predictor.pkl", "wb"))

    print("\n✅ Model saved to models/weather_predictor.pkl")
    print("🎉 Weather predictor training complete!")
