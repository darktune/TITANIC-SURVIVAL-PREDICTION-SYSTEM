"""Flask web app for Titanic survival prediction."""
from pathlib import Path
import pickle

import pandas as pd
from flask import Flask, render_template, request

FEATURE_COLUMNS = ["pclass", "sex", "age", "sibsp", "fare"]

app = Flask(__name__)


def load_model():
    model_path = Path(__file__).resolve().parent / "model" / "titanic_survival_model.pkl"
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found at {model_path}. Train and save the model first."
        )
    with model_path.open("rb") as f:
        return pickle.load(f)


model = load_model()


@app.route("/", methods=["GET", "POST"])
def predict():
    prediction = None
    if request.method == "POST":
        try:
            # Build a one-row DataFrame matching training features
            data = pd.DataFrame(
                [
                    {
                        "pclass": int(request.form.get("pclass", 3)),
                        "sex": request.form.get("sex", "male"),
                        "age": float(request.form.get("age", 30)),
                        "sibsp": int(request.form.get("sibsp", 0)),
                        "fare": float(request.form.get("fare", 32.2)),
                    }
                ]
            )
            pred = model.predict(data)[0]
            prediction = "Survived" if pred == 1 else "Did Not Survive"
        except Exception as exc:  # pragma: no cover
            prediction = f"Error: {exc}"
    return render_template("index.html", prediction=prediction)


if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
