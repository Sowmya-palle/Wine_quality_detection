
from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

from main import train_model, features

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "WineQT.csv"
MODEL_PATH = BASE_DIR / "wine_model.pkl"

# Load dataset
data = pd.read_csv(DATA_PATH)

# Default input values
defaults = data[features].median().to_dict()


def load_model():

    if not MODEL_PATH.exists():
        return train_model()

    return joblib.load(MODEL_PATH)


model = load_model()


# Home page
@app.route("/")
def home():

    return render_template(
        "index.html",
        defaults=defaults
    )


# Prediction route
@app.route("/predict", methods=["POST"])
def predict():

    try:

        input_data = request.get_json()

        values = [
            float(input_data[feature])
            for feature in features
        ]

        if not np.all(np.isfinite(values)):
            raise ValueError("Invalid input")

        input_df = pd.DataFrame(
            [values],
            columns=features
        )

        # Predictions
        prediction = model.predict(input_df)[0]

        probabilities = model.predict_proba(input_df)

        labels = [
            "Low Quality",
            "Medium Quality",
            "High Quality"
        ]

        results = []

        for i, label in enumerate(labels):

            classes = list(model.estimators_[i].classes_)

            if 1 in classes:

                confidence = (
                    probabilities[i][0][classes.index(1)] * 100
                )

            else:
                confidence = 0

            results.append({

                "label": label,

                "prediction": int(prediction[i]),

                "confidence": round(
                    float(confidence), 2
                )

            })

        predicted_labels = [
            item["label"]
            for item in results
            if item["prediction"] == 1
        ]

        return jsonify({

            "results": results,

            "predicted_labels": predicted_labels

        })

    except (ValueError, TypeError, KeyError):

        return jsonify({
            "error": "Please enter valid values in all fields."
        }), 400


if __name__ == "__main__":

    app.run(debug=True)
