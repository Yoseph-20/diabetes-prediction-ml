import pandas as pd

def add_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "Age" in df.columns and "Glucose" in df.columns:
        df["Age_Glucose"] = df["Age"] * df["Glucose"]
    return df
