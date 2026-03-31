import os
import time
import pandas as pd
from districts import districts
from fetch_history import get_history

RAW_DATA_DIR = "data/raw"

def fetch_all_history(start="2022-01-01", end="2024-12-31"):
    os.makedirs(RAW_DATA_DIR, exist_ok=True)

    for name, (lat, lon) in districts.items():
        print(f"\n📌 Fetching: {name} ({lat}, {lon})")

        try:
            df = get_history(lat, lon, start=start, end=end)

            save_path = f"{RAW_DATA_DIR}/{name}_history.csv"
            df.to_csv(save_path, index=False)

            print(f"✅ Saved: {save_path}")
        except Exception as e:
            print(f"❌ Failed for {name}: {e}")

        time.sleep(1)

if __name__ == "__main__":
    fetch_all_history()
