from flask import Flask, render_template, request
import joblib
import numpy as np

# Load model, scaler, features, and defaults
model = joblib.load("model/knn_model.pkl")
scaler = joblib.load("model/scaler.pkl")
features = joblib.load("model/features.pkl")
feature_means = joblib.load("model/feature_means.pkl")

# Important features for UI
important_features = ["ph", "Hardness", "Solids", "Turbidity"]

app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html", features=important_features)

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Fill all features with default mean
        input_data = [feature_means[f] for f in features]

        # Update only important ones from user input
        for i, feature in enumerate(features):
            if feature in important_features:
                input_data[i] = float(request.form[feature])

        # Prepare array
        input_array = np.array(input_data).reshape(1, -1)
        scaled_input = scaler.transform(input_array)

        # Predict
        prediction = model.predict(scaled_input)[0]
        result = "💧 Water is Safe to Drink" if prediction == 1 else "⚠️ Water is NOT Safe to Drink"

        return render_template("result.html", prediction=result)

    except Exception as e:
        return render_template("result.html", prediction=f"Error: {e}")

if __name__ == "__main__":
    app.run(debug=True)
