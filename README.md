# NLP Sentiment Classification — Benchmark & Deployable App

An end-to-end sentiment-analysis project: it **benchmarks a wide range of text
representations** against several classifiers, trains deep-learning models on
the winning setup, and ships them behind a **Flask web app** that can classify
new reviews *and* retrain itself on fresh data.

Built as a graduation project on the **Amazon Review Polarity** and **Twitter
sentiment** datasets.

---

## What's inside

### 1. Representation & model benchmark (`notebooks/`)

The core research question: *which text representation actually classifies
sentiment best, and at what compute cost?* Each notebook cleans and tokenizes
the text, encodes it, trains classifiers, and tracks **accuracy, runtime, and
memory** so the comparison is fair.

| Notebook | Representations compared | Notes |
|----------|--------------------------|-------|
| `01_encoding_benchmark_amazon.ipynb` | TF-IDF, Bag-of-Words, Word2Vec | Classical sparse vs. dense encodings |
| `02_embeddings_benchmark.ipynb` | GloVe, FastText, SBERT, BERT | Pretrained & contextual embeddings × SVM / Logistic Regression / more |
| `03_amazon_deep_learning.ipynb` | Deep learning on Amazon reviews | Keras sequence model |
| `04_twitter_sentiment.ipynb` | Twitter sentiment pipeline | Cleaning, emoji handling, evaluation |

### 2. Deployable Flask app (`app/`)

`app/app.py` is a Flask service that:

- loads a trained Keras (`.h5`) model + its tokenizer,
- cleans and pads incoming text, then predicts sentiment,
- exposes a browser UI (`templates/user_interface.html`),
- and can **fine-tune / retrain** the model on newly labelled data
  (EarlyStopping + ModelCheckpoint, class-weight balancing).

---

## Running it

### Notebooks
```bash
pip install pandas numpy scikit-learn matplotlib seaborn nltk gensim sentence-transformers transformers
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

> **Note on model files:** the trained `.h5` models (~130 MB each) and cached
> embeddings are **not** committed — they exceed GitHub's file limit and are
> `.gitignore`d. Retrain them from the notebooks / the app's retrain flow, or
> reach out for the weights.

---

## Tech stack

**NLP:** TF-IDF, Bag-of-Words, Word2Vec, GloVe, FastText, SBERT, BERT ·
**Modeling:** TensorFlow/Keras, Scikit-learn (SVM, Logistic Regression) ·
**Serving:** Flask, Flask-CORS · **Data:** Pandas, NumPy, NLTK, emoji

---

## Author

**Mohammed Mahrous** — AI/ML Engineer
🌐 [reanuxm.github.io](https://reanuxm.github.io) · 💼 [@ReanuxM](https://github.com/ReanuxM)
