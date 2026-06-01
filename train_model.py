import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

DATA_FILE = "data/sign_data.csv"
MODEL_DIR = "model"
MODEL_FILE = os.path.join(MODEL_DIR, "sign_model.pkl")

os.makedirs(MODEL_DIR, exist_ok=True)

def main():
    if not os.path.exists(DATA_FILE):
        print("No data file found. Run collect_data.py first.")
        return

    data = pd.read_csv(DATA_FILE)

    X = data.drop("label", axis=1)
    y = data["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=150,
        random_state=42
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    print("Accuracy:", accuracy_score(y_test, predictions))
    print()
    print(classification_report(y_test, predictions))

    joblib.dump(model, MODEL_FILE)

    print(f"Model saved to {MODEL_FILE}")

if __name__ == "__main__":
    main()