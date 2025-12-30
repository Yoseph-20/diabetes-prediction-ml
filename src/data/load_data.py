import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

def load_raw_data():
    path = BASE_DIR / "data" / "raw" / "diabetes.csv"
    return pd.read_csv(path)

def load_processed_data(name: str):
    path = BASE_DIR / "data" / "processed" / f"{name}.csv"
    return pd.read_csv(path)
