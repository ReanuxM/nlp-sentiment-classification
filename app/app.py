import html
import os
from tokenize import Double



from flask import Flask, jsonify, render_template, request # type: ignore
from werkzeug.utils import secure_filename # type: ignore
import joblib # type: ignore
from flask_cors import CORS # type: ignore
import string

import pandas as pd, numpy as np, pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import re, html, emoji
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
import nltk
from nltk.corpus import stopwords
from nltk.stem import  SnowballStemmer

from collections import Counter

from tensorflow.keras.preprocessing.text import Tokenizer

app = Flask(__name__)

# Initialize Flask app
app = Flask(__name__)
CORS(app) 



# Store reviews in memory (in a global variable)
reviews = []

# Allowed file types for upload
ALLOWED_EXTENSIONS = {'csv'}

STOP_EXTRA = {
    'eur', 'company', 'compani', 'mn', 'million', 'oper', 'operating',
    'sale', 'sales', 'profit', 'share', 'shares',
    'finnish', 'net', 'said',"'s", "’s",'``',  "''" 
}
def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = html.unescape(text.lower())
    text = re.sub(r'https?://\S+|www\.\S+', ' URL ', text)
    text = emoji.demojize(text, delimiters=(" ", " "))



    return re.sub(r'\s+', ' ', text).strip()
  
def remove_stopwords(text):
    STOP_EXTRA = {
      'eur', 'company', 'compani', 'mn', 'million', 'oper', 'operating',
      'sale', 'sales', 'profit', 'share', 'shares',
      'finnish', 'net', 'said',"'s", "’s",'``',  "''" 
  }
    stop_words = set(stopwords.words('english'))| STOP_EXTRA
    tokens = nltk.word_tokenize(text.lower())
    tokens = [t for t in tokens if t not in stop_words]
    tokens = [t for t in tokens if t not in string.punctuation]  # remove . , ; : etc.
    return " ".join(tokens)
  
def normalize_text(text):
    stemmer = SnowballStemmer("english")
    normalized_text = []
    for word in text.split():
        stemmed_word = stemmer.stem(word)
        normalized_text.append(stemmed_word)
    return ' '.join(normalized_text)  
  
  
  
def trainTwitter():
      print("✅  Model creation  Start")
  

    

      MAX_LEN      = 200                      
      TEXT_COL     = "text"
      LABEL_COL    = "label"  
      TOKEN_PATH   = "tokenizer1.pkl"
      MODEL_PATH   = "model1.h5"
      MODEL_OUT    = "TwitterFineTune.h5"
      CSV_LABELED  = "label_data.csv"
      
      

      df_label = (
          pd.read_csv(CSV_LABELED)              
            .dropna(subset=[TEXT_COL, LABEL_COL])
      )

      with open(TOKEN_PATH, "rb") as f:
          tokenizer = pickle.load(f)
      model = load_model(MODEL_PATH)
      label2code = {'positive': 1, 'neutral': 2,'negative': 3}
      df_labell=df_label
      df_labell['label'] = df_labell['label'].map(label2code).astype(int)
      label2code = {'positive': 1, 'neutral': 2,'negative': 3}
      

      # same class order as the prediction functions: 0 positive, 1 negative, 2 neutral
      ext2int = {1: 0, 3: 1, 2: 2}

      y = df_labell[LABEL_COL].map(ext2int).astype(int).values


      df_labell[TEXT_COL] = (
          df_labell[TEXT_COL]
            .apply(clean_text)
            .apply(remove_stopwords)
            .apply(normalize_text)
      )
      texts = df_labell[TEXT_COL].tolist()
      X_train, X_val, y_train, y_val = train_test_split(
          texts, y, test_size=0.20, random_state=42, stratify=y
      )

      seq_train = tokenizer.texts_to_sequences(X_train) # type: ignore
      seq_val   = tokenizer.texts_to_sequences(X_val) # type: ignore
      X_train_p = pad_sequences(seq_train, maxlen=MAX_LEN, padding="post", truncating="post")
      X_val_p   = pad_sequences(seq_val,   maxlen=MAX_LEN, padding="post", truncating="post")


      weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
      class_weight = {i: w for i, w in enumerate(weights)}


      model.compile(
          optimizer = Adam(1e-4),            
          loss      = "sparse_categorical_crossentropy",
          metrics   = ["accuracy"]
      )

      callbacks = [
          EarlyStopping(patience=3, restore_best_weights=True),
          ModelCheckpoint(MODEL_OUT, save_best_only=True)
      ]

      history = model.fit(
          X_train_p, y_train,
          epochs          = 6,
          batch_size      = 128,
          validation_data = (X_val_p, y_val),
          class_weight    = class_weight,
          callbacks       = callbacks,
          verbose         = 2
      )
      # accuracy on the held-out 20%, measured with the restored best weights
      _, val_acc = model.evaluate(X_val_p, y_val, verbose=0) # type: ignore
      print("✅  Fine-tuning complete — saved:", MODEL_OUT)
      return val_acc
      





def trainAmazon():
      print("✅  Model creation  Start")
  
    

      MAX_LEN      = 200                      
      TEXT_COL     = "text"
      LABEL_COL    = "label"  
      TOKEN_PATH   = "tokenizer2.pkl"
      MODEL_PATH   = "model2.h5"
      CSV_LABELED  = "label_data.csv"
      MODEL_OUT    = "AmazonFineTune.h5"

      

      
      with open(TOKEN_PATH, "rb") as f:
          tokenizer = pickle.load(f)
      model = load_model(MODEL_PATH)
      ext2int = {1: 0, 3: 1}             # external → internal
      



        

      df = (
          pd.read_csv(CSV_LABELED)              
            .dropna(subset=[TEXT_COL, LABEL_COL])
      )


      label2code = {
          'positive': 1,
          'negative': 3,
      }
      df = df[df['label'].isin(['positive', 'negative'])].copy()

      # 2️⃣  map to the required integer codes
      label2code = {'positive': 1, 'negative': 3}
      df['label'] = df['label'].map(label2code).astype(int)
      
      df[LABEL_COL] = df[LABEL_COL]

      df = df[df[LABEL_COL].isin(ext2int.keys())].reset_index(drop=True)


      y = df[LABEL_COL].map(ext2int).astype(int).values


      df["clean"] = (
          df[TEXT_COL]
            .apply(clean_text)
            .apply(remove_stopwords)
            .apply(normalize_text)
      )

  

      texts = df["clean"].tolist()
      X_train, X_val, y_train, y_val = train_test_split(
          texts, y, test_size=0.20, random_state=42, stratify=y
      )

      seq_train = tokenizer.texts_to_sequences(X_train) # type: ignore
      seq_val   = tokenizer.texts_to_sequences(X_val) # type: ignore
      X_train_p = pad_sequences(seq_train, maxlen=MAX_LEN, padding="post", truncating="post")
      X_val_p   = pad_sequences(seq_val,   maxlen=MAX_LEN, padding="post", truncating="post")


      weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
      class_weight = {i: w for i, w in enumerate(weights)}


      model.compile( # type: ignore
          optimizer = Adam(1e-4),            
          loss      = "binary_crossentropy",
          metrics   = ["accuracy"]
      )

      callbacks = [
          EarlyStopping(patience=3, restore_best_weights=True),
          ModelCheckpoint(MODEL_OUT, save_best_only=True)
      ]

      history = model.fit( # type: ignore
          X_train_p, y_train,
          epochs          = 6,
          batch_size      = 64,
          validation_data = (X_val_p, y_val),
          class_weight    = class_weight,
          callbacks       = callbacks,
          verbose         = 2
      )
      # accuracy on the held-out 20%, measured with the restored best weights
      _, val_acc = model.evaluate(X_val_p, y_val, verbose=0) # type: ignore

      print("✅  Fine-tuning complete — saved:", MODEL_OUT)
      return val_acc


def analyseTwitterFineTune():
  print("✅  Predictions Start")
  

  TOKEN_IN    = "tokenizer1.pkl"        
  MODEL_IN    = "TwitterFineTune.h5"   
  CSV_IN      = "unlabel_data.csv" 
  CSV_OUT     = "reviews_with_preds_Twitter.csv" 
  MAX_LEN      = 200                      
  TEXT_COL     = "text"



  idx2label = {0: "positive", 1: "negative", 2: "neutral"}


  with open(TOKEN_IN, "rb") as f:
      tokenizer = pickle.load(f)
  model = load_model(MODEL_IN)

  df_unlabel = pd.read_csv(CSV_IN)
  df_unlabel[TEXT_COL] = (
          df_unlabel[TEXT_COL]
            .apply(clean_text)
            .apply(remove_stopwords)
            .apply(normalize_text)
      )
  texts = df_unlabel[TEXT_COL].astype(str).tolist()


  

  seqs = tokenizer.texts_to_sequences(texts)
  X_pad = pad_sequences(seqs, maxlen=MAX_LEN, padding="post", truncating="post")


  probas = model.predict(X_pad, batch_size=256)
  pred_idx = probas.argmax(axis=1)
  pred_labels = [idx2label[i] for i in pred_idx]


  df_unlabel["label"]    = pred_labels
  df_unlabel.to_csv(CSV_OUT, index=False)



  counts = pd.Series(pred_labels).value_counts().reindex(idx2label.values()).fillna(0)
  # ---------- 6. top words ----------
  all_text      = ' '.join(texts)

  top_words     = Counter(all_text.split(' ')).most_common(10)

  
  return counts,top_words
  
  
def analyseAmazonFineTune():
  print("✅  Predictions Start")
  

  TOKEN_IN    = "tokenizer2.pkl"        
  MODEL_IN    = "AmazonFineTune.h5"   
  CSV_IN      = "unlabel_data.csv" 
  CSV_OUT     = "reviews_with_preds_Amazon.csv" 
  MAX_LEN      = 200                      
  TEXT_COL     = "text"

  idx2label = {0: "positive", 1: "negative"}

  df_unlabel = pd.read_csv(CSV_IN)

  with open(TOKEN_IN, "rb") as f:
      tokenizer = pickle.load(f)
  model = load_model(MODEL_IN)

  df_unlabel = pd.read_csv(CSV_IN)
  df_unlabel[TEXT_COL] = (
        df_unlabel[TEXT_COL]
          .apply(clean_text)
          .apply(remove_stopwords)
          .apply(normalize_text)
    )
  
  texts = df_unlabel[TEXT_COL].astype(str).tolist()



  seqs = tokenizer.texts_to_sequences(texts)
  X_pad = pad_sequences(seqs, maxlen=MAX_LEN, padding="post", truncating="post")


  probas = model.predict(X_pad, batch_size=256).flatten()   

  pred_idx = (probas > 0.5).astype(int)                     
  pred_labels = [idx2label[i] for i in pred_idx]


  df_unlabel["label"]    = pred_labels
  df_unlabel.to_csv(CSV_OUT, index=False)



  counts = (pd.Series(pred_labels).value_counts().reindex(idx2label.values()).fillna(0))

  # counts = pd.Series(pred_labels).value_counts().reindex(idx2label.values()).fillna(0)
  # ---------- 6. top words ----------
  all_text      = ' '.join(texts)

  top_words     = Counter(all_text.split(' ')).most_common(10)
  print("✅  Predictions finish")
  

  
  return counts,top_words

def analyseTwitter():
  print("✅  Predictions Start")
  
  TOKEN_IN    = "tokenizer1.pkl"        
  MODEL_IN    = "model1.h5"   
  CSV_IN      = "unlabel_data.csv" 
  CSV_OUT     = "reviews_with_preds_Amazon.csv" 
  TEXT_COL     = "text"
  model = load_model('model1.h5')
  tokenizer = joblib.load('tokenizer1.pkl')
  
  
  df_unlabel = pd.read_csv(CSV_IN)
  df_unlabel[TEXT_COL] = (
        df_unlabel[TEXT_COL]
          .apply(clean_text)
          .apply(remove_stopwords)
          .apply(normalize_text)
    )
  texts = df_unlabel['text'].tolist()  

  sequences = tokenizer.texts_to_sequences(texts)

  padded_sequences = pad_sequences(sequences, maxlen=200)

  predictions = model.predict(padded_sequences)

  predicted_classes = np.argmax(predictions, axis=1)

  class_labels = ['positive', 'negative', 'neutral']  
  predicted_labels = [class_labels[label] for label in predicted_classes]
  df_unlabel['label'] = predicted_labels
  df_unlabel.to_csv(CSV_OUT, index=False)

  idx2label = {0: "positive", 1: "negative", 2: "neutral"}
  counts = pd.Series(predicted_labels).value_counts().reindex(idx2label.values()).fillna(0)
  # ---------- 6. top words ----------
  all_text      = ' '.join(texts)

  top_words     = Counter(all_text.split(' ')).most_common(10)
  print("✅  Predictions finish")
  

  return counts,top_words

def analyseAmazon():
  print("✅  Predictions Start")
  



   
  CSV_IN      = "unlabel_data.csv" 
               
  TEXT_COL     = "text"

  model = load_model('model2.h5')
  

  
  tokenizer = joblib.load('tokenizer2.pkl')
  
  
  df_unlabel = pd.read_csv(CSV_IN)
  df_unlabel[TEXT_COL] = (
        df_unlabel[TEXT_COL]
          .apply(clean_text)
          .apply(remove_stopwords)
          .apply(normalize_text)
    )
  

  idx2label = {0: "positive", 1: "negative"}
  
  texts = df_unlabel['text'].tolist()  

  sequences = tokenizer.texts_to_sequences(texts)

  padded_sequences = pad_sequences(sequences, maxlen=200)

  predictions = model.predict(padded_sequences)

  pred_idx = (predictions > 0.5).astype(int).ravel()   # shape (N,)
  pred_labels = [idx2label[int(i)] for i in pred_idx]

  df_unlabel['label'] = pred_labels
  df_unlabel.to_csv('predicted_results.csv', index=False)

  counts = pd.Series(pred_labels).value_counts().reindex(idx2label.values()).fillna(0)
  # ---------- 6. top words ----------
  all_text      = ' '.join(texts)

  top_words     = Counter(all_text.split(' ')).most_common(10)
  print("✅  Predictions finish")
  

  return counts,top_words
  



      
      
  






 
@app.route('/')
def home():
    return render_template('user_interface.html')

@app.route("/upload_csv", methods=["POST"])
def upload_csv():
    state = request.form.get("state")              # label / unlabel / …

    file = request.files["csv_file"]
    global fineutneName 
    fineutneName = 'name'
    

    # 1️⃣  choose a fixed name based on the state
    if state == "label":
        target_name = "label_data.csv"
        fineutneName = file.filename.replace(".csv", "")
    elif state == "unlabel":
        target_name = "unlabel_data.csv"
    else:
        # keep the original filename but make it safe
        target_name = secure_filename(file.filename)

    target_path =  target_name
    print("saving:", target_path)
    print("Name :", file.filename.replace(".csv", ""))

    # 2️⃣  save and read
    file.save(target_path)
    




    return jsonify({"success": True, "message": 'Success'})


@app.route('/createModel', methods=['POST'])

def createModel():

    # ---------- 1. read request ----------
    body = request.get_json(force=True)        # {"model":"model1"}
    model_key = body.get('model', 'model1')    # default = model1
  
  




    # ---------- 3. load assets ----------
    if model_key=='model1':

      val_acc = trainTwitter()
      
      
    if model_key=='model2':
      val_acc = trainAmazon()
      




    # ---------- 7. response ----------
    return jsonify({
        'success'        : True,
        'NewModuleName': 'Twitter Fine Tune Model On '+fineutneName if model_key == 'model1' else 'Amazon Fine Tune Model On '+fineutneName,
        'Accuarcy': round(val_acc * 100, 1),   # validation accuracy, in percent
        

    })

@app.route('/trainAndRegisterModel', methods=['POST'])

def trainAndRegisterModel():

    # ---------- 1. read request ----------
    body = request.get_json(force=True)        # {"model":"model1"}
    model_key = body['model']  # default = model1


    print('='*10)
    print(model_key)
    print('='*10)
    

    
    counts = {}

    top_words = []
    



    # ---------- 3. load assets ----------
    if 'TwitterFineTune' in model_key:
    

      
      counts,top_words = analyseTwitterFineTune()
      
      
    if 'AmazonFineTune' in model_key:
      counts,top_words = analyseAmazonFineTune()
      
      
    if model_key=='model1':
      counts,top_words = analyseTwitter()
    if model_key=='model2':
      counts,top_words = analyseAmazon()
      

    print('='*10)
    print(counts)
    print('='*10)
                   # pandas → Python int

    # ---------- 7. response ----------
    return jsonify({
      'success'        : True,
      'positive_count': int(counts['positive']),
      'negative_count': int(counts['negative']),
      'neutral_count' :  int(counts.get('neutral',  0)),
        'top_words'      : [{'word': w, 'count': c} for w, c in top_words]
    })


if __name__ == '__main__':
    app.run(debug=True)
