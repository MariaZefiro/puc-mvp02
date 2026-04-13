const API_URL = "http://127.0.0.1:5000/predict";

const form = document.getElementById("predict-form");
const loadSpamButton = document.getElementById("load-spam");
const loadHamButton = document.getElementById("load-ham");
const resultSection = document.getElementById("result");
const predictionValue = document.getElementById("prediction-value");
const predictionId = document.getElementById("prediction-id");
const confidenceValue = document.getElementById("confidence-value");
const errorElement = document.getElementById("error");

const presets = {
	spam: {
		num_words: 180,
		num_characters: 1300,
		num_exclamation_marks: 8,
		num_links: 3,
		has_suspicious_link: 1,
		num_attachments: 0,
		has_attachment: 0,
		sender_reputation_score: 0.12,
		email_hour: 2,
		email_day_of_week: 6,
		is_weekend: 1,
		num_recipients: 25,
		contains_money_terms: 1,
		contains_urgency_terms: 1,
	},
	ham: {
		num_words: 52,
		num_characters: 340,
		num_exclamation_marks: 0,
		num_links: 0,
		has_suspicious_link: 0,
		num_attachments: 1,
		has_attachment: 1,
		sender_reputation_score: 0.93,
		email_hour: 11,
		email_day_of_week: 2,
		is_weekend: 0,
		num_recipients: 1,
		contains_money_terms: 0,
		contains_urgency_terms: 0,
	},
};

function fillPreset(name) {
	const preset = presets[name];
	for (const [fieldName, fieldValue] of Object.entries(preset)) {
		const input = form.elements.namedItem(fieldName);
		if (input) {
			input.value = fieldValue;
		}
	}
	resultSection.classList.add("hidden");
	errorElement.classList.add("hidden");
}

function resetFeedback() {
	errorElement.textContent = "";
	errorElement.classList.add("hidden");
}

function showError(message) {
	resultSection.classList.add("hidden");
	errorElement.textContent = message;
	errorElement.classList.remove("hidden");
}

form.addEventListener("submit", async (event) => {
	event.preventDefault();
	resetFeedback();

	const formData = new FormData(form);
	const payload = Object.fromEntries(formData.entries());

	try {
		const response = await fetch(API_URL, {
			method: "POST",
			headers: {
				"Content-Type": "application/json",
			},
			body: JSON.stringify(payload),
		});

		const data = await response.json();
		if (!response.ok) {
			showError(data.error || "Falha ao consultar a API.");
			return;
		}

		predictionValue.textContent = data.class_name || "-";
		predictionId.textContent = data.prediction;
		confidenceValue.textContent =
			typeof data.confidence === "number"
				? `${(data.confidence * 100).toFixed(2)}%`
				: "Não disponível";

		resultSection.classList.remove("hidden");
	} catch (error) {
		showError("Não foi possível conectar ao back-end. Verifique se a API está ativa.");
	}
});

loadSpamButton.addEventListener("click", () => fillPreset("spam"));
loadHamButton.addEventListener("click", () => fillPreset("ham"));

fillPreset("ham");
