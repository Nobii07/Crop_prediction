from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load saved models
model = joblib.load("models/crop_model.pkl")
scaler = joblib.load("models/scaler.pkl")
label_encoder = joblib.load("models/label_encoder.pkl")

@app.route("/", methods=["GET", "POST"])
def home():
    if request.method == "POST":
        try:
            fym = float(request.form["fym"])
            n = float(request.form["n"])
            p2o5 = float(request.form["p2o5"])
            k2o = float(request.form["k2o"])

            # Prepare input for prediction
            features = np.array([[fym, n, p2o5, k2o]])
            features_scaled = scaler.transform(features)

            # Predict the crop
            crop_index = model.predict(features_scaled)[0]
            crop_name = label_encoder.inverse_transform([crop_index])[0]

            return render_template("index.html", crop=crop_name)
        
        except Exception as e:
            return render_template("index.html", crop=f"Error: {e}")

    return render_template("index.html", crop=None)

if __name__ == "__main__":
    app.run(debug=True)
