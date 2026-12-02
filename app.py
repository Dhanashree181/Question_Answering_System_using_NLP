"""Flask backend.  Run:  python app.py   then open http://127.0.0.1:5000"""
import os
import random

from flask import Flask, jsonify, request

from qa_engine import QAEngine, evaluate, load_squad, nltk_lab

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "..", "data")
FRONT = os.path.join(BASE, "..", "frontend")
CANDIDATES = ["dev-v2.0.json", "dev-v1.1.json", "train-v2.0.json", "train-v1.1.json", "sample.json"]
MAX_PARAGRAPHS = 3000

app = Flask(__name__, static_folder=FRONT, static_url_path="")


def load_default_paragraphs():
    for name in CANDIDATES:
        path = os.path.join(DATA, name)
        if os.path.exists(path):
            return load_squad(path, MAX_PARAGRAPHS), name
    raise FileNotFoundError("Put a SQuAD json file inside the data/ folder.")


PARAS, DATASET_NAME = load_default_paragraphs()
print(f"Loaded {len(PARAS)} passages from {DATASET_NAME}. Building TF-IDF index...")
ENGINE = QAEngine(PARAS)
print("Ready.")


@app.get("/")
def index():
    return app.send_static_file("index.html")


@app.get("/api/info")
def info():
    return jsonify(dataset=DATASET_NAME, passages=len(PARAS),
                   questions=sum(len(p["qas"]) for p in PARAS))


@app.get("/api/random")
def random_question():
    p = random.choice([p for p in PARAS if p["qas"]])
    qa = random.choice(p["qas"])
    return jsonify(question=qa["question"], answers=qa["answers"], title=p["title"])


@app.post("/api/ask")
def ask():
    d = request.get_json(force=True)
    q = (d.get("question") or "").strip()
    if not q:
        return jsonify(error="Please type a question."), 400
    return jsonify(ENGINE.answer(q, d.get("context"), float(d.get("threshold", 0.3))))


@app.post("/api/nltk")
def nltk_route():
    text = (request.get_json(force=True).get("text") or "").strip()
    if not text:
        return jsonify(error="Please enter some text."), 400
    return jsonify(nltk_lab(text))


@app.post("/api/evaluate")
def evaluate_route():
    d = request.get_json(force=True)
    n = max(10, min(int(d.get("n", 200)), 1000))
    return jsonify(evaluate(PARAS, n=n, threshold=float(d.get("threshold", 0.3))))


if __name__ == "__main__":
    app.run(debug=False, port=5000)
