"""Train the fake-news text classifier and save model.pkl + vectorizer.pkl.

Usage:
    python train_text_model.py                 # logistic regression (default)
    python train_text_model.py --model nb      # multinomial naive Bayes
    python train_text_model.py --data path/to/WELFake_Dataset.csv

Dataset: WELFake (columns: title, text, label). Download it from Kaggle and
place it at data/WELFake_Dataset.csv (the data/ folder is git-ignored).
"""
import argparse
import pickle
import re

import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

parser = argparse.ArgumentParser()
parser.add_argument("--data", default="data/WELFake_Dataset.csv")
parser.add_argument("--model", choices=["lr", "nb"], default="lr")
args = parser.parse_args()

try:
    stop_words = set(stopwords.words("english"))
except LookupError:
    nltk.download("stopwords")
    stop_words = set(stopwords.words("english"))
stemmer = PorterStemmer()


def preprocess(text):
    words = re.sub("[^a-zA-Z]", " ", str(text)).lower().split()
    return " ".join(stemmer.stem(w) for w in words if w not in stop_words)


df = pd.read_csv(args.data).dropna(subset=["title", "text", "label"])
X_text = (df["title"] + " " + df["text"]).apply(preprocess)
y = df["label"].astype(int)

vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(X_text)  # sparse matrix: no .toarray() needed

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LogisticRegression(max_iter=1000) if args.model == "lr" else MultinomialNB()
model.fit(X_train, y_train)

pred = model.predict(X_test)
print("Model:", type(model).__name__)
print("Test accuracy: %.4f" % accuracy_score(y_test, pred))
print(classification_report(y_test, pred, digits=4))

with open("model.pkl", "wb") as f:
    pickle.dump(model, f)
with open("vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)
print("Saved model.pkl and vectorizer.pkl")
