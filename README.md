# 📧 SMS Spam Classifier

> A machine learning pipeline to classify SMS messages as **Spam** or **Ham** using NLP and multiple classification algorithms.

---

## 📁 Project Structure

```
spam-classifier/
├── data/
│   └── spam.csv                 # SMS Spam Collection dataset
├── models/
│   ├── best_model.pkl           # Saved best-performing pipeline
│   ├── label_encoder.pkl        # Label encoder (ham/spam → 0/1)
│   └── metadata.json            # Model metrics summary
├── reports/
│   ├── label_distribution.png   # Class balance chart
│   ├── model_comparison.png     # Metric bar chart across models
│   ├── confusion_matrix.png     # Best model confusion matrix
│   ├── roc_curves.png           # ROC curves for all models
│   ├── feature_distribution.png # Message length distributions
│   └── classification_report.txt
├── src/
│   ├── train.py                 # Full training pipeline
│   └── predict.py               # Inference / interactive classifier
└── README.md
```

---

## 🗂️ Dataset

**SMS Spam Collection** from Kaggle  
→ https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset

| Class | Count | % |
|-------|-------|---|
| Ham   | 4,825 | 86.6% |
| Spam  | 747   | 13.4% |
| **Total** | **5,572** | |

The dataset is a collection of SMS messages labelled as *spam* or *ham* (legitimate). It is one of the most widely used benchmarks for text classification.

**To use the original Kaggle CSV**, place it at `data/spam.csv`. The file should have columns `v1` (label) and `v2` (message), **or** `label` and `message` — both formats are supported automatically.

---

## 🔧 Setup

### Prerequisites
- Python 3.8+
- pip

### Install dependencies

```bash
pip install pandas numpy scikit-learn matplotlib seaborn nltk joblib
```

### Download NLTK data (one-time)

```python
import nltk
nltk.download('stopwords')
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('wordnet')
```

---

## 🚀 Usage

### 1. Train the models

```bash
python src/train.py
```

This will:
- Load and preprocess the dataset
- Train 4 classifier pipelines
- Evaluate using 5-fold cross-validation
- Save the best model to `models/best_model.pkl`
- Generate all visualizations in `reports/`

### 2. Predict a message

**Command-line:**
```bash
python src/predict.py "Congratulations! You've won a FREE iPhone. Text WIN to 87777"
```

**Interactive mode:**
```bash
python src/predict.py
```
Then type any message and press Enter to classify it.

---

## 🧹 Text Preprocessing Pipeline

Each raw message goes through:

| Step | Action | Example |
|------|--------|---------|
| Lowercase | Normalize case | `"FREE"` → `"free"` |
| URL removal | Replace with token | `"http://..."` → `"URL"` |
| Number removal | Replace with token | `"12345"` → `"NUM"` |
| Punctuation strip | Remove non-alpha | `"win!"` → `"win"` |
| Tokenization | Split into words | `"claim now"` → `["claim", "now"]` |
| Stop-word removal | Drop common words | `"to", "the", "is"` removed |
| Lemmatization | Reduce to root form | `"winning"` → `"win"` |

---

## 🤖 Models Trained

| Model | Vectorizer | Notes |
|-------|-----------|-------|
| **Naive Bayes** | TF-IDF (1–2 grams) | Fast, strong baseline for text |
| **Logistic Regression** | TF-IDF (1–2 grams) | Probabilistic, well-calibrated |
| **Linear SVM** | TF-IDF (1–2 grams) | High-margin classifier |
| **Random Forest** | TF-IDF (1–2 grams) | Ensemble, robust to noise |

All models use a **scikit-learn Pipeline** that chains vectorization + classification, ensuring the transform is fit only on training data (no data leakage).

---

## 📊 Results

All four models achieved near-perfect scores on this dataset. Typical results:

| Model | Accuracy | Precision | Recall | F1-Score | AUC |
|-------|----------|-----------|--------|----------|-----|
| Naive Bayes | 0.9982 | 0.9933 | 0.9933 | 0.9933 | 0.9997 |
| Logistic Regression | 0.9982 | 0.9933 | 0.9933 | 0.9933 | 0.9999 |
| Linear SVM | 0.9982 | 0.9933 | 0.9933 | 0.9933 | — |
| Random Forest | 0.9973 | 0.9862 | 0.9933 | 0.9897 | 0.9998 |

> The best model is selected automatically by F1-score and saved.

---

## 📈 Visualizations

After training, the following charts are generated in `reports/`:

| File | Description |
|------|------------|
| `label_distribution.png` | Bar + pie chart of ham vs spam counts |
| `model_comparison.png` | Side-by-side accuracy/precision/recall/F1 for all models |
| `confusion_matrix.png` | Heatmap of true vs predicted labels for the best model |
| `roc_curves.png` | ROC curves for probabilistic models |
| `feature_distribution.png` | Message length & word count distribution by class |

---

## 🔍 Key Observations

- **Spam messages** tend to be longer, contain more uppercase letters, digits, and special characters (`!`, `£`, `$`).
- **TF-IDF with bigrams** captures phrases like `"win free"`, `"claim now"` that are strong spam signals.
- **Naive Bayes** is an excellent baseline for spam detection due to the near-independence of word features.
- The dataset is imbalanced (~87% ham), so **F1-score** and **AUC** are more meaningful metrics than raw accuracy.

---

## 🏗️ Architecture Overview

```
Raw SMS
   │
   ▼
┌─────────────────────────────────┐
│  Text Preprocessing             │
│  lowercase → URL/NUM tokens     │
│  → strip punctuation → tokenize │
│  → remove stopwords → lemmatize │
└──────────────┬──────────────────┘
               │
               ▼
┌─────────────────────────────────┐
│  TF-IDF Vectorizer              │
│  max_features=10,000            │
│  ngram_range=(1, 2)             │
│  sublinear_tf=True              │
└──────────────┬──────────────────┘
               │
               ▼
┌─────────────────────────────────┐
│  Classifier                     │
│  (NB / LR / SVM / RF)           │
└──────────────┬──────────────────┘
               │
               ▼
         HAM  /  SPAM
```

---

## 📦 Saved Artifacts

| File | Description |
|------|------------|
| `models/best_model.pkl` | Full scikit-learn Pipeline (vectorizer + classifier) |
| `models/label_encoder.pkl` | Maps 0→ham, 1→spam |
| `models/metadata.json` | Serialized metrics for the best model |

Load and use the model in your own code:

```python
import joblib

pipeline = joblib.load('models/best_model.pkl')
le       = joblib.load('models/label_encoder.pkl')

msg      = "You have won a free prize! Call now to claim."
label    = le.inverse_transform(pipeline.predict([msg]))[0]
print(label)  # → spam
```

---

## 🔮 Possible Extensions

- **Deep learning**: Replace TF-IDF + classifier with LSTM, BERT, or DistilBERT
- **Feature engineering**: Add URL count, all-caps ratio, exclamation density as extra features
- **Hyperparameter tuning**: Use `GridSearchCV` or `Optuna` to optimize model parameters
- **Class imbalance**: Apply SMOTE oversampling or class-weight adjustments
- **Web app**: Wrap `predict.py` in a Flask/FastAPI endpoint

---

## 📜 License

MIT — free to use, modify, and distribute.

---

*Built with scikit-learn, NLTK, pandas, matplotlib, and seaborn.*
