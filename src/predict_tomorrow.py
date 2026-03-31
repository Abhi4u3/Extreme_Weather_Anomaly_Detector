import os
import pickle
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(BASE_DIR, "models", "weather_predictor.pkl")
LIVE_DIR   = os.path.join(BASE_DIR, "data", "live")

model = pickle.load(open(MODEL_PATH, "rb"))

model = pickle.load(open(MODEL_PATH, "rb"))

def predict_for_district(district):
    files = sorted(os.listdir(LIVE_DIR))
    if not files:
        raise FileNotFoundError("No live data in data/live/")
    
    latest_csv = f"{LIVE_DIR}/{files[-1]}"
    df = pd.read_csv(latest_csv)

    row = df[df["district"] == district]

    if row.empty:
        raise ValueError(f"District '{district}' not found in live CSV")

    row = row.iloc[0]

    X = [[
        row["temp"],
        row["humidity"],
        row["pressure"],
        row["rain"]
    ]]
    pred = model.predict(X)[0]

    return {
        "district": district,
        "temp_tomorrow": round(pred[0], 2),
        "humidity_tomorrow": round(pred[1], 2),
        "pressure_tomorrow": round(pred[2], 2),
        "rain_tomorrow": round(pred[3], 2)
    }

if __name__ == "__main__":
    print(predict_for_district("Ernakulam"))
