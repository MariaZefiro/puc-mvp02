from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from flask import Flask, jsonify, request
from flask_cors import CORS

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "modelo_spam.pkl"
FEATURE_COLUMNS = [
	"num_words",
	"num_characters",
	"num_exclamation_marks",
	"num_links",
	"has_suspicious_link",
	"num_attachments",
	"has_attachment",
	"sender_reputation_score",
	"email_hour",
	"email_day_of_week",
	"is_weekend",
	"num_recipients",
	"contains_money_terms",
	"contains_urgency_terms",
]


def load_model(model_path: Path) -> Any:
	try:
		with model_path.open("rb") as model_file:
			raw_model = pickle.load(model_file)
	except Exception:
		raw_model = joblib.load(model_path)

	return getattr(raw_model, "best_estimator_", raw_model)


app = Flask(__name__)
CORS(app)
model = load_model(MODEL_PATH)


def parse_features(payload: dict[str, Any]) -> pd.DataFrame:
	missing = [feature for feature in FEATURE_COLUMNS if feature not in payload]
	if missing:
		raise ValueError(f"Campos obrigatórios ausentes: {', '.join(missing)}")

	row = {
		"num_words": int(payload["num_words"]),
		"num_characters": int(payload["num_characters"]),
		"num_exclamation_marks": int(payload["num_exclamation_marks"]),
		"num_links": int(payload["num_links"]),
		"has_suspicious_link": int(payload["has_suspicious_link"]),
		"num_attachments": int(payload["num_attachments"]),
		"has_attachment": int(payload["has_attachment"]),
		"sender_reputation_score": float(payload["sender_reputation_score"]),
		"email_hour": int(payload["email_hour"]),
		"email_day_of_week": int(payload["email_day_of_week"]),
		"is_weekend": int(payload["is_weekend"]),
		"num_recipients": int(payload["num_recipients"]),
		"contains_money_terms": int(payload["contains_money_terms"]),
		"contains_urgency_terms": int(payload["contains_urgency_terms"]),
	}

	if not 0 <= row["sender_reputation_score"] <= 1:
		raise ValueError("sender_reputation_score deve estar entre 0 e 1")
	if not 0 <= row["email_hour"] <= 23:
		raise ValueError("email_hour deve estar entre 0 e 23")
	if not 0 <= row["email_day_of_week"] <= 6:
		raise ValueError("email_day_of_week deve estar entre 0 e 6")

	return pd.DataFrame([row], columns=FEATURE_COLUMNS)


@app.get("/health")
def health_check():
	return jsonify({"status": "ok", "model_loaded": model is not None})


@app.post("/predict")
def predict():
	payload = request.get_json(silent=True) or {}
	try:
		features = parse_features(payload)
	except (TypeError, ValueError) as error:
		return jsonify({"error": str(error)}), 400

	predicted_class = int(model.predict(features)[0])
	response = {
		"prediction": predicted_class,
		"class_name": "spam" if predicted_class == 1 else "ham",
	}

	if hasattr(model, "predict_proba"):
		probabilities = model.predict_proba(features)[0]
		max_probability = float(max(probabilities))
		response["confidence"] = round(max_probability, 4)

	return jsonify(response)


if __name__ == "__main__":
	app.run(host="0.0.0.0", port=5000, debug=True)
