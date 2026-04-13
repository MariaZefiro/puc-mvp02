from __future__ import annotations

import pickle
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "modelo_spam.pkl"


def carregar_modelo():
	try:
		with MODEL_PATH.open("rb") as model_file:
			raw_model = pickle.load(model_file)
	except Exception:
		raw_model = joblib.load(MODEL_PATH)

	return getattr(raw_model, "best_estimator_", raw_model)


def identificar_rotulo_spam(classes):
	prioridades = {"spam", "junk", "scam", "fraud", "1", "true"}

	for class_name in classes:
		normalized = str(class_name).strip().lower()
		if normalized in prioridades:
			return class_name

	if 1 in classes:
		return 1

	return classes[-1]


def test_desempenho_modelo_spam():
	modelo = carregar_modelo()

	dados = [
		# spam
		{"num_words": 180, "num_characters": 1300, "num_exclamation_marks": 8, "num_links": 3, "has_suspicious_link": 1, "num_attachments": 0, "has_attachment": 0, "sender_reputation_score": 0.12, "email_hour": 2, "email_day_of_week": 6, "is_weekend": 1, "num_recipients": 25, "contains_money_terms": 1, "contains_urgency_terms": 1},
		# ham
		{"num_words": 40, "num_characters": 240, "num_exclamation_marks": 0, "num_links": 0, "has_suspicious_link": 0, "num_attachments": 1, "has_attachment": 1, "sender_reputation_score": 0.92, "email_hour": 10, "email_day_of_week": 2, "is_weekend": 0, "num_recipients": 1, "contains_money_terms": 0, "contains_urgency_terms": 0},
		# spam
		{"num_words": 120, "num_characters": 860, "num_exclamation_marks": 6, "num_links": 2, "has_suspicious_link": 1, "num_attachments": 0, "has_attachment": 0, "sender_reputation_score": 0.21, "email_hour": 1, "email_day_of_week": 5, "is_weekend": 1, "num_recipients": 17, "contains_money_terms": 1, "contains_urgency_terms": 1},
		# ham
		{"num_words": 65, "num_characters": 420, "num_exclamation_marks": 1, "num_links": 0, "has_suspicious_link": 0, "num_attachments": 0, "has_attachment": 0, "sender_reputation_score": 0.86, "email_hour": 15, "email_day_of_week": 3, "is_weekend": 0, "num_recipients": 2, "contains_money_terms": 0, "contains_urgency_terms": 0},
		# spam
		{"num_words": 95, "num_characters": 700, "num_exclamation_marks": 7, "num_links": 4, "has_suspicious_link": 1, "num_attachments": 0, "has_attachment": 0, "sender_reputation_score": 0.18, "email_hour": 0, "email_day_of_week": 0, "is_weekend": 1, "num_recipients": 31, "contains_money_terms": 1, "contains_urgency_terms": 1},
		# ham
		{"num_words": 55, "num_characters": 360, "num_exclamation_marks": 0, "num_links": 1, "has_suspicious_link": 0, "num_attachments": 1, "has_attachment": 1, "sender_reputation_score": 0.88, "email_hour": 11, "email_day_of_week": 1, "is_weekend": 0, "num_recipients": 1, "contains_money_terms": 0, "contains_urgency_terms": 0},
		# spam
		{"num_words": 150, "num_characters": 980, "num_exclamation_marks": 5, "num_links": 2, "has_suspicious_link": 1, "num_attachments": 1, "has_attachment": 1, "sender_reputation_score": 0.15, "email_hour": 3, "email_day_of_week": 4, "is_weekend": 0, "num_recipients": 19, "contains_money_terms": 1, "contains_urgency_terms": 1},
		# ham
		{"num_words": 48, "num_characters": 300, "num_exclamation_marks": 0, "num_links": 0, "has_suspicious_link": 0, "num_attachments": 0, "has_attachment": 0, "sender_reputation_score": 0.95, "email_hour": 9, "email_day_of_week": 2, "is_weekend": 0, "num_recipients": 3, "contains_money_terms": 0, "contains_urgency_terms": 0},
		# spam
		{"num_words": 135, "num_characters": 910, "num_exclamation_marks": 6, "num_links": 3, "has_suspicious_link": 1, "num_attachments": 0, "has_attachment": 0, "sender_reputation_score": 0.2, "email_hour": 4, "email_day_of_week": 6, "is_weekend": 1, "num_recipients": 27, "contains_money_terms": 1, "contains_urgency_terms": 1},
		# ham
		{"num_words": 70, "num_characters": 510, "num_exclamation_marks": 1, "num_links": 1, "has_suspicious_link": 0, "num_attachments": 2, "has_attachment": 1, "sender_reputation_score": 0.9, "email_hour": 14, "email_day_of_week": 3, "is_weekend": 0, "num_recipients": 2, "contains_money_terms": 0, "contains_urgency_terms": 0},
	]

	y_true = [1, 0, 1, 0, 1, 0, 1, 0, 1, 0]
	x_test = pd.DataFrame(dados)
	y_pred = modelo.predict(x_test)
	classes = list(getattr(modelo, "classes_", []))

	if classes:
		spam_label = identificar_rotulo_spam(classes)
		if spam_label != 1:
			y_true = [spam_label if label == 1 else label for label in y_true]

		precision = precision_score(y_true, y_pred, pos_label=spam_label)
		recall = recall_score(y_true, y_pred, pos_label=spam_label)
		f1 = f1_score(y_true, y_pred, pos_label=spam_label)
	else:
		precision = precision_score(y_true, y_pred, pos_label=1)
		recall = recall_score(y_true, y_pred, pos_label=1)
		f1 = f1_score(y_true, y_pred, pos_label=1)

	accuracy = accuracy_score(y_true, y_pred)

	assert accuracy >= 0.80, f"Acurácia abaixo do esperado: {accuracy:.3f}"
	assert precision >= 0.80, f"Precisão (spam) abaixo do esperado: {precision:.3f}"
	assert recall >= 0.80, f"Recall (spam) abaixo do esperado: {recall:.3f}"
	assert f1 >= 0.80, f"F1-score (spam) abaixo do esperado: {f1:.3f}"
