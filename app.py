"""TruthLens - a small Flask app that checks news text and face images.

Routes
    GET  /          chat-style dashboard (shows the last 20 text checks)
    POST /fake      form field "news"  -> JSON {result, confidence}
    POST /deepfake  file field "image" -> JSON {result, confidence}
"""
import os
import pickle
import re
import sqlite3
import tempfile

import nltk
from flask import Flask, jsonify, render_template, request
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

import deepfake_model

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "history.db")
ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}

# In the WELFake data used for training, label 1 marks FAKE/unreliable news
# and 0 marks real news. If you retrain on a dataset with the opposite
# convention, change this one value.
FAKE_LABEL = 1

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # reject uploads over 5 MB

# ---------------------------------------------------------------- text model
with open(os.path.join(BASE_DIR, "model.pkl"), "rb") as f:
    model = pickle.load(f)
with open(os.path.join(BASE_DIR, "vectorizer.pkl"), "rb") as f:
    vectorizer = pickle.load(f)

try:
    stop_words = set(stopwords.words("english"))
except LookupError:
    nltk.download("stopwords")
    stop_words = set(stopwords.words("english"))
stemmer = PorterStemmer()


def preprocess(text):
    """Same cleaning as training: letters only, lowercase, stop-words out, stemmed."""
    words = re.sub("[^a-zA-Z]", " ", str(text)).lower().split()
    return " ".join(stemmer.stem(w) for w in words if w not in stop_words)


# ------------------------------------------------------------------ history
def db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("CREATE TABLE IF NOT EXISTS history(text TEXT, result TEXT)")
    return conn


def error(message, status):
    # The dashboard prints d.result, so errors use the same JSON shape.
    return jsonify({"result": "Error: " + message, "confidence": 0}), status


# ------------------------------------------------------------------- routes
@app.route("/")
def home():
    with db() as conn:
        rows = conn.execute(
            "SELECT text, result FROM history ORDER BY rowid DESC LIMIT 20"
        ).fetchall()
    return render_template("dashboard.html", history=rows)


@app.route("/fake", methods=["POST"])
def fake():
    text = request.form.get("news", "").strip()
    if not text:
        return error("please enter some news text.", 400)

    vector = vectorizer.transform([preprocess(text)])
    prediction = model.predict(vector)[0]
    confidence = round(float(max(model.predict_proba(vector)[0])) * 100, 2)
    result = "Fake News ❌" if prediction == FAKE_LABEL else "Real News ✅"

    with db() as conn:
        conn.execute("INSERT INTO history VALUES (?, ?)", (text, result))
    return jsonify({"result": result, "confidence": confidence})


@app.route("/deepfake", methods=["POST"])
def deepfake():
    file = request.files.get("image")
    if file is None or file.filename == "":
        return error("please choose an image.", 400)
    extension = os.path.splitext(file.filename)[1].lower()
    if extension not in ALLOWED_EXTENSIONS:
        return error("use a PNG, JPG or WEBP image.", 400)

    # Save to a temporary file (never trust the user's file name) and delete it afterwards.
    fd, path = tempfile.mkstemp(suffix=extension)
    os.close(fd)
    try:
        file.save(path)
        result, confidence = deepfake_model.predict_image(path)
    except deepfake_model.ModelNotAvailable as exc:
        return error(str(exc), 503)
    except Exception as exc:  # unreadable or corrupt image
        return error("could not process the image (%s)." % exc, 400)
    finally:
        os.remove(path)
    return jsonify({"result": result, "confidence": confidence})


if __name__ == "__main__":
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1")
