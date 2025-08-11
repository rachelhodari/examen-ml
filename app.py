from __future__ import annotations

from flask import Flask, render_template, request
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
import numpy as np
import os
import random

app = Flask(__name__)


# --------------------------
# Demo Models (loaded once)
# --------------------------
# Random Forest on Iris dataset
iris = load_iris()
rf_model = RandomForestClassifier(n_estimators=200, random_state=42)
rf_model.fit(iris.data, iris.target)
iris_feature_names = iris.feature_names
iris_target_names = iris.target_names

# Simple NLP sentiment-like classifier (toy data)
# This is intentionally small just to demonstrate input/output behavior.
sample_texts = [
    "I love machine learning, it is amazing and useful",
    "This course is great and very informative",
    "I am happy with this project",
    "I dislike errors and bugs",
    "This is terrible and disappointing",
    "I am sad when the model fails",
]
sample_labels = [1, 1, 1, 0, 0, 0]  # 1=positive, 0=negative
nlp_pipeline = make_pipeline(TfidfVectorizer(), LogisticRegression(max_iter=1000, solver="liblinear"))
nlp_pipeline.fit(sample_texts, sample_labels)
nlp_label_names = ["Négatif", "Positif"]

# Tiny LLM-like: character bigram model for demo text generation
# Train simple bigram probabilities from a small corpus.
corpus = (
    "machine learning is fascinating and powerful. "
    "random forest models are ensemble methods. "
    "nlp enables computers to understand human language. "
    "large language models can generate coherent text. "
)

bigram_counts: dict[tuple[str, str], int] = {}
unigrams: dict[str, int] = {}
for i in range(len(corpus) - 1):
    a, b = corpus[i], corpus[i + 1]
    unigrams[a] = unigrams.get(a, 0) + 1
    bigram_counts[(a, b)] = bigram_counts.get((a, b), 0) + 1


def generate_text_bigram(prompt: str, max_tokens: int = 80, temperature: float = 1.0) -> str:
    if not prompt:
        prompt = "m"
    out = list(prompt)
    current = prompt[-1]
    for _ in range(max_tokens):
        # collect candidates
        candidates = [(b, c) for (a, b), c in bigram_counts.items() if a == current]
        if not candidates:
            break
        chars, counts = zip(*candidates)
        probs = np.array(counts, dtype=float)
        # temperature
        if temperature <= 0:
            temperature = 1e-6
        probs = np.power(probs, 1.0 / temperature)
        probs = probs / probs.sum()
        next_char = random.choices(chars, weights=probs, k=1)[0]
        out.append(next_char)
        current = next_char
    return "".join(out)


# --------------------------
# Routes
# --------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/random-forest", methods=["GET", "POST"])
def random_forest():
    prediction = None
    probabilities = None
    if request.method == "POST":
        try:
            sepal_length = float(request.form.get("sepal_length", ""))
            sepal_width = float(request.form.get("sepal_width", ""))
            petal_length = float(request.form.get("petal_length", ""))
            petal_width = float(request.form.get("petal_width", ""))
            features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
            proba = rf_model.predict_proba(features)[0]
            pred_idx = int(np.argmax(proba))
            prediction = iris_target_names[pred_idx].title()
            probabilities = {
                iris_target_names[i].title(): float(p) for i, p in enumerate(proba)
            }
        except Exception:
            prediction = "Erreur dans les entrées. Veuillez vérifier vos valeurs."
            probabilities = None
    return render_template(
        "random_forest.html",
        feature_names=["Sepal length", "Sepal width", "Petal length", "Petal width"],
        target_names=[name.title() for name in iris_target_names],
        prediction=prediction,
        probabilities=probabilities,
    )


@app.route("/nlp", methods=["GET", "POST"])
def nlp():
    text = None
    predicted_label = None
    proba_map = None
    if request.method == "POST":
        text = request.form.get("text", "").strip()
        if text:
            # For binary logistic, predict_proba returns [p(0), p(1)]
            proba = nlp_pipeline.predict_proba([text])[0]
            pred_idx = int(np.argmax(proba))
            predicted_label = nlp_label_names[pred_idx]
            proba_map = {nlp_label_names[i]: float(p) for i, p in enumerate(proba)}
    return render_template(
        "nlp.html",
        text=text,
        predicted_label=predicted_label,
        proba_map=proba_map,
        label_names=nlp_label_names,
    )


@app.route("/llm", methods=["GET", "POST"])
def llm():
    output = None
    prompt = ""
    max_tokens = 80
    temperature = 0.9
    if request.method == "POST":
        prompt = request.form.get("prompt", "").strip()
        try:
            max_tokens = int(request.form.get("max_tokens", 80))
        except Exception:
            max_tokens = 80
        try:
            temperature = float(request.form.get("temperature", 0.9))
        except Exception:
            temperature = 0.9
        output = generate_text_bigram(prompt, max_tokens=max_tokens, temperature=temperature)
    return render_template(
        "llm.html",
        prompt=prompt,
        output=output,
        max_tokens=max_tokens,
        temperature=temperature,
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)

