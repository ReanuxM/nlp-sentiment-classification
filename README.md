# NLP Sentiment Classification: Benchmark and Flask App

A sentiment-analysis project in two parts: a **benchmark of seven text
representations** across classical classifiers, and a **Flask web app** that
classifies uploaded text with Keras models and can fine-tune them on newly
labelled data.

Graduation project at the Islamic University of Madinah, developed in a team of
three, using the **Amazon Review Polarity** and **Twitter sentiment** datasets.

---

## What's inside

### 1. Representation & model benchmark (`notebooks/`)

The core research question: *which text representation actually classifies
sentiment best, and at what compute cost?* Each notebook cleans and tokenizes
the text, encodes it, trains classical classifiers (SVM, Logistic Regression,
Random Forest, XGBoost, LightGBM and others), and tracks **accuracy, runtime, and
memory**.

| Notebook | Representations compared | Data |
|----------|--------------------------|------|
| `01_encoding_benchmark_amazon.ipynb` | TF-IDF, Bag-of-Words, Word2Vec | Amazon reviews, 1,000 for training and 1,000 for testing |
| `02_embeddings_benchmark.ipynb` | GloVe, FastText, SBERT, BERT | 10,000 Amazon reviews; an early run scored on its training sample, so see notebook 03 for held-out results |
| `03_amazon_deep_learning.ipynb` | GloVe, FastText, SBERT, BERT | Amazon reviews, 30,000 for training and 30,000 for testing |
| `04_twitter_sentiment.ipynb` | GloVe, FastText, SBERT, BERT | 15,000 tweets, balanced over three classes, 20% held out |

Despite its file name, notebook 03 uses pretrained embeddings with classical
classifiers; it does not train a neural network.

**Best results in the notebooks** (SVM with SBERT in both cases):

| Task | Accuracy on held-out data |
|------|---------------------------|
| Amazon reviews, two classes (notebook 03) | 85.0% |
| Tweets, three classes (notebook 04) | 64.5% |

**Final model:** the three-class LSTM developed in the graduation project achieved
**96.0% accuracy** and a macro-F1 of 0.956 on 32.6K held-out tweets, from a dataset
of 163K. It is a different model from the classical classifiers above, which were
trained on a balanced sample of 12,000 tweets. The reference labels were derived
from TextBlob polarity scores, so the result shows agreement with a lexicon-based
method; performance against human annotation has not been evaluated. The training
code for this model is not in the repository yet.

### 2. Flask app (`app/`)

`app/app.py` is a Flask service that:

- loads a trained Keras (`.h5`) model + its tokenizer,
- cleans and pads incoming text, then predicts sentiment,
- exposes a browser UI (`templates/user_interface.html`),
- and can **fine-tune** the model on newly labelled data (EarlyStopping,
  ModelCheckpoint, class-weight balancing), then report the accuracy measured on
  the 20% of that data held out for validation.

---

## Running it

### Notebooks
```bash
pip install pandas numpy scikit-learn matplotlib seaborn nltk gensim sentence-transformers transformers torch xgboost lightgbm psutil unidecode
jupyter notebook
```
> The notebooks were written against local dataset paths. Point the `read_csv`
> calls at your own copy of the Amazon Review Polarity / Twitter datasets.

### App
```bash
cd app
pip install -r requirements.txt
python app.py
```

> **Note on model files:** the app needs the trained base models (`model1.h5` for
> tweets, `model2.h5` for Amazon reviews, about 130 MB each). They exceed GitHub's
> file limit and are not in this repository. Contact me for the weights.

---

## Tech stack

**NLP:** TF-IDF, Bag-of-Words, Word2Vec, GloVe, FastText, SBERT, BERT ·
**Modeling:** TensorFlow/Keras, Scikit-learn (SVM, Logistic Regression) ·
**Serving:** Flask, Flask-CORS · **Data:** Pandas, NumPy, NLTK, emoji

---

## Author

**Mohammed Mahrous** · Applied AI Engineering
🌐 [reanuxm.github.io](https://reanuxm.github.io) · 💼 [@ReanuxM](https://github.com/ReanuxM)
