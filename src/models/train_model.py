import pandas as pd
import joblib
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, GridSearchCV

BASE_DIR = Path(__file__).resolve().parents[2]

def train_model():
    data_path = BASE_DIR / "data" / "processed" / "balanced_data.csv"
    df = pd.read_csv(data_path)

    X = df.drop(columns=["Outcome"])
    y = df["Outcome"]

    model = RandomForestClassifier(random_state=42)

    param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [None, 5, 10]
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    grid = GridSearchCV(
        model,
        param_grid,
        cv=cv,
        scoring="f1",
        n_jobs=-1
    )

    grid.fit(X, y)

    best_model = grid.best_estimator_

    joblib.dump(best_model, BASE_DIR / "models" / "final_model.pkl")

    return best_model

if __name__ == "__main__":
    train_model()
