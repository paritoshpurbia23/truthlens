from flask import Flask, render_template, request, jsonify
import pickle, re, sqlite3, os
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from deepfake_model import predict_image

app = Flask(__name__)

# DB
conn = sqlite3.connect("history.db", check_same_thread=False)
cur = conn.cursor()
cur.execute("CREATE TABLE IF NOT EXISTS history(text TEXT, result TEXT)")

# Models
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

nltk.download('stopwords')
ps = PorterStemmer()
stop_words = set(stopwords.words('english'))

def preprocess(text):
    text = re.sub('[^a-zA-Z]', ' ', str(text))
    text = text.lower().split()
    text = [ps.stem(w) for w in text if w not in stop_words]
    return ' '.join(text)

@app.route("/")
def home():
    cur.execute("SELECT * FROM history ORDER BY rowid DESC LIMIT 20")
    return render_template("dashboard.html", history=cur.fetchall())

@app.route("/fake", methods=["POST"])
def fake():
    text = request.form["news"]

    processed = preprocess(text)
    vector = vectorizer.transform([processed])
    pred = model.predict(vector)
    proba = model.predict_proba(vector)

    confidence = round(max(proba[0]) * 100, 2)
    result = "Real News ✅" if pred[0] == 1 else "Fake News ❌"

    cur.execute("INSERT INTO history VALUES (?,?)", (text, result))
    conn.commit()

    return jsonify({"result": result, "confidence": confidence})

@app.route("/deepfake", methods=["POST"])
def deepfake():
    file = request.files["image"]

    path = os.path.join("static", file.filename)
    file.save(path)

    result, confidence = predict_image(path)

    return jsonify({
        "result": result,
        "confidence": confidence,
        "img": path
    })

if __name__ == "__main__":
    app.run(debug=True)