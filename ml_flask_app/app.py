from flask import Flask, render_template, request
import pickle
import numpy as np
import os

app = Flask(__name__)

# Load model safely
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, "model.pkl")
model = pickle.load(open(model_path, "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        f1 = float(request.form["f1"])
        f2 = float(request.form["f2"])
        f3 = float(request.form["f3"])
        f4 = float(request.form["f4"])
        f5 = float(request.form["f5"])

        features = np.zeros(30)
        features[:5] = [f1, f2, f3, f4, f5]

        prediction = model.predict([features])

        result = "Malignant (Cancer Detected)" if prediction[0] == 0 else "Benign (No Cancer)"

        return render_template("index.html", prediction_text=result)

    except Exception as e:
        return render_template("index.html", prediction_text="Invalid Input")

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
