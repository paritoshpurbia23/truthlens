# TruthLens

A small Flask web app that checks **news text** for signs of being fake and **face images** for signs of being manipulated, through a simple chat-style dashboard.

> **Status:** work in progress, built as a learning project. Results are indicative only and must not be used to decide what is true. See [Limitations](#limitations).

<!-- Add a screenshot of the dashboard here, for example:
![TruthLens dashboard](docs/screenshots/dashboard.png) -->

## Features

- **Fake-news check:** paste an article or headline and get a Real/Fake label with a confidence score.
- **Image check:** upload a face image and get a Real/Fake label with a confidence score.
- **History:** the last 20 text checks are stored locally (SQLite) and shown in the sidebar.
- **Runs without TensorFlow:** the text detector works on its own; the image detector is optional.

## How it works

| Part | Approach |
|------|----------|
| Text detector | Text is cleaned (letters only, lowercase, stop-words removed, Porter stemming), converted to TF-IDF features (5,000 terms), then classified by a scikit-learn model. Trained on the WELFake dataset. |
| Image detector | A small convolutional neural network (3 convolution + pooling blocks, dense layer, dropout, sigmoid output) built with TensorFlow/Keras on 224×224 images. |
| Web app | Flask serves `templates/dashboard.html` and two JSON endpoints, `/fake` and `/deepfake`. |

## Project structure

```
truthlens/
├── app.py                    # Flask app and routes
├── deepfake_model.py         # Loads the CNN and predicts on one image
├── train_text_model.py       # Trains the text model, saves model.pkl + vectorizer.pkl
├── train_deepfake.py         # Trains the image CNN, saves deepfake_model.h5
├── fake_news_model.ipynb     # Original exploration notebook
├── model.pkl                 # Trained text classifier
├── vectorizer.pkl            # Fitted TF-IDF vectorizer
├── templates/dashboard.html  # Web interface
├── requirements.txt          # Core dependencies
└── requirements-deepfake.txt # Adds TensorFlow for the image detector
```

## Getting started

### 1. Install

```bash
git clone https://github.com/paritoshpurbia23/truthlens.git
cd truthlens
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

The first run downloads the NLTK stop-word list automatically.

### 2. Run

```bash
python app.py
```

Open <http://127.0.0.1:5000>. The **Fake News** mode works immediately because the trained text model is included.

### 3. Enable the image detector (optional)

The trained image model is not stored in the repository because of its size, so you train it once:

1. Install TensorFlow: `pip install -r requirements-deepfake.txt` (use a Python version supported by your TensorFlow release, such as 3.10 or 3.11).
2. Put a real-vs-fake face image dataset in this layout (the `data/` folder is git-ignored):
   ```
   data/deepfake/real_and_fake_face/
   ├── training_real/   *.jpg
   └── training_fake/   *.jpg
   ```
3. Train: `python train_deepfake.py`. This creates `deepfake_model.h5`, `deepfake_classes.json` and `deepfake_metrics.json`.
4. Restart the app.

Until the model exists, the image upload returns a clear "model not found" message instead of crashing.

### Retraining the text model (optional)

Download the [WELFake dataset](https://www.kaggle.com/datasets/saurabhshahane/fake-news-classification) from Kaggle, save it as `data/WELFake_Dataset.csv`, then run:

```bash
python train_text_model.py            # logistic regression (default)
python train_text_model.py --model nb # multinomial naive Bayes
```

The script prints accuracy, precision, recall and F1 on a 20% held-out split and overwrites `model.pkl` and `vectorizer.pkl`.

## API

| Endpoint | Method | Input | Response |
|----------|--------|-------|----------|
| `/fake` | POST | form field `news` | `{"result": "Fake News ❌", "confidence": 94.5}` |
| `/deepfake` | POST | file field `image` (PNG, JPG, WEBP, up to 5 MB) | `{"result": "Real ✅", "confidence": 81.2}` |

Errors use the same shape, for example `{"result": "Error: please enter some news text.", "confidence": 0}`.

## Results

| Model | Result | Notes |
|-------|--------|-------|
| Logistic regression (TF-IDF) | **94.46% accuracy** | From `fake_news_model.ipynb`: 80/20 split, `random_state=42`, WELFake dataset. |
| Multinomial naive Bayes (the model currently saved in `model.pkl`) | Not recorded | Re-run `train_text_model.py --model nb` to measure it. |
| Image CNN | Not recorded | Run `train_deepfake.py`; it writes the validation accuracy to `deepfake_metrics.json`. |

Update this table with your own measured numbers after retraining.

## Limitations

- **Style, not truth:** the text model learns word patterns in one dataset. It does not check facts and can be wrong on news from other sources, languages or time periods.
- **Small image model:** the CNN is trained for only a few epochs on a small dataset and is not expected to detect images from modern generators.
- **No authentication:** there is no login, and the history is shared by everyone who uses the local instance.
- **Pickle files:** `model.pkl` and `vectorizer.pkl` load only with the pinned scikit-learn version. Only load pickle files you trust.

## Roadmap

- [ ] Evaluate and record metrics for the saved text and image models
- [ ] Compare against a transformer-based text classifier
- [ ] Add explanation of which words influenced a text prediction
- [ ] Add automated tests and a Dockerfile
- [ ] Deploy a public demo

## Datasets and credits

- **WELFake:** Verma, P. K., Agrawal, P., Amorim, I., & Prodan, R. (2021). *WELFake: Word Embedding Over Linguistic Features for Fake News Detection.* IEEE Transactions on Computational Social Systems, 8(4), 881–893.
- **Face images:** a public real-vs-fake face dataset; follow the license of the dataset you download.

## License

Released under the [MIT License](LICENSE).
