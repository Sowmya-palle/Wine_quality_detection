
import pandas as pd
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.multioutput import MultiOutputClassifier
from sklearn.metrics import classification_report, f1_score

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "WineQT.csv"
MODEL_PATH = BASE_DIR / "wine_model.pkl"

features = [
    "fixed acidity",
    "volatile acidity",
    "citric acid",
    "residual sugar",
    "chlorides",
    "free sulfur dioxide",
    "total sulfur dioxide",
    "density",
    "pH",
    "sulphates",
    "alcohol"
]


def train_model():

    # Load dataset
    data = pd.read_csv(DATA_PATH)

    # Input
    X = data[features]

    # Multi-label output
    y = pd.DataFrame({
        "Low Quality": (data["quality"] <= 5).astype(int),
        "Medium Quality": (
            data["quality"].between(5, 6)
        ).astype(int),
        "High Quality": (data["quality"] >= 7).astype(int)
    })

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.20,
        random_state=42
    )

    # Random Forest
    rf = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    )

    # Multi-label model
    model = MultiOutputClassifier(rf)

    # Training
    model.fit(X_train, y_train)

    # Testing
    predictions = model.predict(X_test)

    print("\nClassification Report")

    for i, label in enumerate(y.columns):

        print("\n", label)

        print(classification_report(
            y_test.iloc[:, i],
            predictions[:, i],
            zero_division=0
        ))

    print(
        "Micro F1 Score:",
        f1_score(y_test, predictions, average="micro")
    )

    # Save model
    joblib.dump(model, MODEL_PATH)

    print("\nModel trained successfully!")
    print("Model saved successfully!")

    return model


if __name__ == "__main__":
    train_model()
