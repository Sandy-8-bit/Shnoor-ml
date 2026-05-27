"""
predict.py — Load saved model and classify new messages
Usage:
    python predict.py "Congratulations! You've won a free iPhone. Text WIN to 87777"
    python predict.py  (interactive mode)
"""

import re
import sys
import joblib
import os
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

MODEL_DIR = os.path.join(os.path.dirname(__file__), '../models')

STOPWORDS  = set(stopwords.words('english'))
LEMMATIZER = WordNetLemmatizer()

def preprocess(text: str) -> str:
    text = text.lower()
    text = re.sub(r'http\S+|www\S+',  ' URL ', text)
    text = re.sub(r'\d+',             ' NUM ', text)
    text = re.sub(r'[^a-z\s]',        ' ',     text)
    text = re.sub(r'\s+',             ' ',     text).strip()
    tokens = word_tokenize(text)
    tokens = [LEMMATIZER.lemmatize(t) for t in tokens if t not in STOPWORDS and len(t) > 1]
    return ' '.join(tokens)

def load_model():
    pipeline = joblib.load(os.path.join(MODEL_DIR, 'best_model.pkl'))
    le       = joblib.load(os.path.join(MODEL_DIR, 'label_encoder.pkl'))
    return pipeline, le

def predict(message: str, pipeline, le) -> dict:
    clean = preprocess(message)
    label_enc = pipeline.predict([clean])[0]
    label = le.inverse_transform([label_enc])[0]

    try:
        proba = pipeline.predict_proba([clean])[0]
        confidence = float(max(proba))
        spam_prob  = float(proba[list(le.classes_).index('spam')])
    except AttributeError:
        confidence = None
        spam_prob  = None

    return {
        'message'    : message,
        'prediction' : label.upper(),
        'confidence' : confidence,
        'spam_prob'  : spam_prob,
    }

if __name__ == '__main__':
    pipeline, le = load_model()

    if len(sys.argv) > 1:
        msg = ' '.join(sys.argv[1:])
        result = predict(msg, pipeline, le)
        print(f"\n  Message    : {result['message']}")
        print(f"  Prediction : {result['prediction']}")
        if result['confidence']:
            print(f"  Confidence : {result['confidence']*100:.1f}%")
            print(f"  Spam prob  : {result['spam_prob']*100:.1f}%")
    else:
        print("\n=== Spam Classifier — Interactive Mode ===")
        print("Type a message (or 'quit' to exit)\n")
        while True:
            msg = input("Message: ").strip()
            if msg.lower() in ('quit', 'exit', 'q'):
                break
            if not msg:
                continue
            result = predict(msg, pipeline, le)
            label = result['prediction']
            icon  = '🚨' if label == 'SPAM' else '✅'
            print(f"  {icon} {label}", end='')
            if result['spam_prob'] is not None:
                print(f"  (spam probability: {result['spam_prob']*100:.1f}%)")
            else:
                print()
