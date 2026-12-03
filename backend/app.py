from flask import Flask, request, jsonify, send_from_directory
import sys
from pathlib import Path
import json
from datetime import datetime


# ==============================
# PROJECT PATHS
# ==============================

BASE_DIR = Path(__file__).resolve().parents[1]

HISTORY_FILE = BASE_DIR / "prediction_history.json"

sys.path.append(str(BASE_DIR))


# ==============================
# IMPORT MODEL + SHAP
# ==============================

from src.models.predict_20 import predict_severity_20
from src.explainability.shap_explainer_20 import explain_prediction_20


# ==============================
# FLASK APP
# ==============================

app = Flask(
    __name__,
    static_folder=str(BASE_DIR / "frontend"),
    static_url_path=""
)


# ==============================
# HOME PAGE
# ==============================

@app.route("/")
def home():
    return send_from_directory(
        str(BASE_DIR / "frontend"),
        "index.html"
    )


# ==============================
# PREDICTION HISTORY
# ==============================

def save_prediction_history(data, severity, top_features):

    history = []

    if HISTORY_FILE.exists():

        try:

            with open(HISTORY_FILE, "r", encoding="utf-8") as file:
                history = json.load(file)

        except Exception:

            history = []

    history_entry = {
        "date_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "predicted_severity": int(severity),
        "top_features": top_features
    }

    history.append(history_entry)

    with open(HISTORY_FILE, "w", encoding="utf-8") as file:
        json.dump(history, file, indent=4)


# ==============================
# PREDICT API
# ==============================

@app.route("/predict", methods=["POST"])
def predict():

    try:

        data = request.get_json()

        if not data:

            return jsonify({
                "success": False,
                "error": "No input data provided"
            }), 400


        # 20-feature model prediction
        severity = predict_severity_20(data)


        # SHAP explanation
        explanation = explain_prediction_20(data)


        # Save history
        save_prediction_history(
            data,
            severity,
            explanation["top_features"]
        )


        return jsonify({
            "success": True,
            "predicted_severity": int(severity),
            "top_features": explanation["top_features"]
        })


    except Exception as e:

        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


# ==============================
# HISTORY API
# ==============================

@app.route("/history", methods=["GET"])
def history():

    try:

        if HISTORY_FILE.exists():

            with open(
                HISTORY_FILE,
                "r",
                encoding="utf-8"
            ) as file:

                history_data = json.load(file)

        else:

            history_data = []


        return jsonify({
            "success": True,
            "history": history_data
        })


    except Exception as e:

        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


# ==============================
# RUN FLASK
# ==============================

if __name__ == "__main__":

    print("======================================")
    print("Traffic Accident Severity Prediction")
    print("======================================")
    print("Project Directory:", BASE_DIR)
    print("Frontend Directory:", BASE_DIR / "frontend")
    print("Index File:", BASE_DIR / "frontend" / "index.html")
    print("Index Exists:", (BASE_DIR / "frontend" / "index.html").exists())
    print("======================================")

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )