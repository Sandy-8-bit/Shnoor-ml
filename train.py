"""
Spam/Ham SMS Classifier
=======================
Trains multiple ML models and saves the best one.
Dataset: SMS Spam Collection (Kaggle) — or the bundled data/spam.csv
"""

import os
import re
import json
import joblib
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    classification_report, roc_curve
)
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────
DATA_PATH  = os.path.join(os.path.dirname(__file__), '../data/spam.csv')
MODEL_DIR  = os.path.join(os.path.dirname(__file__), '../models')
REPORT_DIR = os.path.join(os.path.dirname(__file__), '../reports')

os.makedirs(MODEL_DIR,  exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

print("=" * 60)
print("  SMS SPAM CLASSIFIER — Training Pipeline")
print("=" * 60)

df = pd.read_csv(DATA_PATH)
# Support both common column-naming conventions
if 'v1' in df.columns:
    df = df.rename(columns={'v1': 'label', 'v2': 'message'})
df = df[['label', 'message']].dropna()

print(f"\n[1] Data loaded  →  {df.shape[0]:,} rows")
print(df['label'].value_counts().to_string())

# ─────────────────────────────────────────────
# 2. TEXT PREPROCESSING
# ─────────────────────────────────────────────
STOPWORDS  = set(stopwords.words('english'))
LEMMATIZER = WordNetLemmatizer()

def preprocess(text: str) -> str:
    text = text.lower()
    text = re.sub(r'http\S+|www\S+',  ' URL ',   text)   # URLs
    text = re.sub(r'\d+',             ' NUM ',   text)   # numbers
    text = re.sub(r'[^a-z\s]',        ' ',       text)   # punctuation
    text = re.sub(r'\s+',             ' ',       text).strip()
    tokens = word_tokenize(text)
    tokens = [LEMMATIZER.lemmatize(t) for t in tokens if t not in STOPWORDS and len(t) > 1]
    return ' '.join(tokens)

df['clean_message'] = df['message'].apply(preprocess)

# Add hand-crafted features
df['msg_len']       = df['message'].apply(len)
df['num_words']     = df['message'].apply(lambda x: len(x.split()))
df['num_uppercase'] = df['message'].apply(lambda x: sum(1 for c in x if c.isupper()))
df['num_digits']    = df['message'].apply(lambda x: sum(1 for c in x if c.isdigit()))
df['num_special']   = df['message'].apply(lambda x: len(re.findall(r'[!$£%&@#]', x)))

print("\n[2] Preprocessing complete")

# ─────────────────────────────────────────────
# 3. ENCODE LABELS & SPLIT
# ─────────────────────────────────────────────
le = LabelEncoder()
df['label_enc'] = le.fit_transform(df['label'])   # ham=0, spam=1

X = df['clean_message']
y = df['label_enc']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"\n[3] Train: {len(X_train):,}  |  Test: {len(X_test):,}")

# ─────────────────────────────────────────────
# 4. BUILD PIPELINES
# ─────────────────────────────────────────────
TFIDF_PARAMS = dict(
    max_features=10_000,
    ngram_range=(1, 2),
    sublinear_tf=True,
    min_df=2,
)

models = {
    'Naive Bayes (TF-IDF)': Pipeline([
        ('tfidf', TfidfVectorizer(**TFIDF_PARAMS)),
        ('clf',   MultinomialNB(alpha=0.1)),
    ]),
    'Logistic Regression': Pipeline([
        ('tfidf', TfidfVectorizer(**TFIDF_PARAMS)),
        ('clf',   LogisticRegression(C=1.0, max_iter=1000, random_state=42)),
    ]),
    'Linear SVM': Pipeline([
        ('tfidf', TfidfVectorizer(**TFIDF_PARAMS)),
        ('clf',   LinearSVC(C=1.0, random_state=42, max_iter=2000)),
    ]),
    'Random Forest': Pipeline([
        ('tfidf', TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
        ('clf',   RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)),
    ]),
}

# ─────────────────────────────────────────────
# 5. TRAIN + EVALUATE
# ─────────────────────────────────────────────
results = {}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

print("\n[4] Training & evaluating models …\n")
print(f"{'Model':<28} {'CV-F1':>8} {'Acc':>8} {'Prec':>8} {'Rec':>8} {'F1':>8} {'AUC':>8}")
print("-" * 80)

for name, pipe in models.items():
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)

    # AUC (only for models with predict_proba)
    try:
        y_prob = pipe.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, y_prob)
    except AttributeError:
        y_prob = None
        auc = float('nan')

    cv_f1  = cross_val_score(pipe, X_train, y_train, cv=cv, scoring='f1').mean()
    acc    = accuracy_score(y_test, y_pred)
    prec   = precision_score(y_test, y_pred)
    rec    = recall_score(y_test, y_pred)
    f1     = f1_score(y_test, y_pred)

    results[name] = dict(
        pipeline=pipe, y_pred=y_pred, y_prob=y_prob,
        cv_f1=cv_f1, accuracy=acc, precision=prec,
        recall=rec, f1=f1, auc=auc,
    )
    print(f"{name:<28} {cv_f1:>8.4f} {acc:>8.4f} {prec:>8.4f} {rec:>8.4f} {f1:>8.4f} {auc:>8.4f}")

# ─────────────────────────────────────────────
# 6. SELECT & SAVE BEST MODEL
# ─────────────────────────────────────────────
best_name = max(results, key=lambda k: results[k]['f1'])
best      = results[best_name]

model_path = os.path.join(MODEL_DIR, 'best_model.pkl')
meta_path  = os.path.join(MODEL_DIR, 'metadata.json')

joblib.dump(best['pipeline'], model_path)
joblib.dump(le, os.path.join(MODEL_DIR, 'label_encoder.pkl'))

meta = {
    'best_model'  : best_name,
    'accuracy'    : round(best['accuracy'],  4),
    'precision'   : round(best['precision'], 4),
    'recall'      : round(best['recall'],    4),
    'f1_score'    : round(best['f1'],        4),
    'auc'         : round(best['auc'],       4) if not np.isnan(best['auc']) else None,
    'classes'     : list(le.classes_),
    'test_size'   : len(X_test),
    'train_size'  : len(X_train),
}
with open(meta_path, 'w') as f:
    json.dump(meta, f, indent=2)

print(f"\n[5] Best model: {best_name}")
print(f"    Saved → {model_path}")

# ─────────────────────────────────────────────
# 7. VISUALIZATIONS
# ─────────────────────────────────────────────
print("\n[6] Generating visualizations …")

plt.rcParams.update({'font.family': 'monospace', 'font.size': 11})
FIG_KW = dict(facecolor='#0f0f1a', tight_layout=True)

NEON   = ['#00ffe5', '#ff4ecd', '#ffe600', '#7b61ff', '#ff6b35']
BG     = '#0f0f1a'
PANEL  = '#1a1a2e'

# ── A. Label Distribution ──
fig, axes = plt.subplots(1, 2, figsize=(12, 5), **FIG_KW)
counts = df['label'].value_counts()
ax = axes[0]
bars = ax.bar(counts.index, counts.values, color=[NEON[0], NEON[1]], edgecolor='white', linewidth=0.5)
ax.set_facecolor(PANEL); ax.set_title('Label Distribution', color='white', fontsize=14, pad=10)
ax.tick_params(colors='white'); ax.spines[:].set_color('#333')
for b in bars:
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+30, f'{int(b.get_height()):,}',
            ha='center', color='white', fontsize=11, fontweight='bold')
ax.set_facecolor(PANEL); ax.set_ylabel('Count', color='white')

ax2 = axes[1]
ax2.pie(counts.values, labels=counts.index, colors=[NEON[0], NEON[1]],
        autopct='%1.1f%%', startangle=140, textprops={'color': 'white'},
        wedgeprops={'edgecolor': BG, 'linewidth': 2})
ax2.set_facecolor(PANEL); ax2.set_title('Class Proportion', color='white', fontsize=14, pad=10)
plt.savefig(os.path.join(REPORT_DIR, 'label_distribution.png'), dpi=140, bbox_inches='tight', facecolor=BG)
plt.close()

# ── B. Model Comparison ──
metrics = ['accuracy', 'precision', 'recall', 'f1']
names   = list(results.keys())
vals    = {m: [results[n][m] for n in names] for m in metrics}

x = np.arange(len(names))
width = 0.2
fig, ax = plt.subplots(figsize=(14, 6), **FIG_KW)
ax.set_facecolor(PANEL)
for i, (met, color) in enumerate(zip(metrics, NEON)):
    ax.bar(x + i*width, vals[met], width, label=met.capitalize(), color=color, alpha=0.85, edgecolor='white', linewidth=0.3)
ax.set_xticks(x + width*1.5); ax.set_xticklabels(names, rotation=15, ha='right', color='white')
ax.tick_params(colors='white'); ax.spines[:].set_color('#333')
ax.set_ylim(0.8, 1.01); ax.set_ylabel('Score', color='white')
ax.set_title('Model Comparison — Test Set Metrics', color='white', fontsize=14, pad=10)
ax.legend(facecolor=PANEL, labelcolor='white', edgecolor='#444')
plt.savefig(os.path.join(REPORT_DIR, 'model_comparison.png'), dpi=140, bbox_inches='tight', facecolor=BG)
plt.close()

# ── C. Confusion Matrix (best) ──
cm = confusion_matrix(y_test, best['y_pred'])
fig, ax = plt.subplots(figsize=(6, 5), **FIG_KW)
ax.set_facecolor(PANEL)
sns.heatmap(cm, annot=True, fmt='d', cmap='YlOrRd',
            xticklabels=le.classes_, yticklabels=le.classes_,
            linewidths=1, linecolor=BG, ax=ax,
            annot_kws={'size': 16, 'weight': 'bold', 'color': 'white'})
ax.set_xlabel('Predicted', color='white', labelpad=8)
ax.set_ylabel('Actual',    color='white', labelpad=8)
ax.set_title(f'Confusion Matrix\n{best_name}', color='white', fontsize=13, pad=12)
ax.tick_params(colors='white')
plt.savefig(os.path.join(REPORT_DIR, 'confusion_matrix.png'), dpi=140, bbox_inches='tight', facecolor=BG)
plt.close()

# ── D. ROC Curves ──
fig, ax = plt.subplots(figsize=(8, 6), **FIG_KW)
ax.set_facecolor(PANEL)
ax.plot([0,1],[0,1],'--', color='#555', linewidth=1.2)
for i, (name, res) in enumerate(results.items()):
    if res['y_prob'] is not None:
        fpr, tpr, _ = roc_curve(y_test, res['y_prob'])
        ax.plot(fpr, tpr, color=NEON[i], linewidth=2, label=f"{name} (AUC={res['auc']:.3f})")
ax.set_xlabel('False Positive Rate', color='white'); ax.set_ylabel('True Positive Rate', color='white')
ax.set_title('ROC Curves', color='white', fontsize=14, pad=10)
ax.tick_params(colors='white'); ax.spines[:].set_color('#333')
ax.legend(facecolor=PANEL, labelcolor='white', edgecolor='#444', fontsize=9)
plt.savefig(os.path.join(REPORT_DIR, 'roc_curves.png'), dpi=140, bbox_inches='tight', facecolor=BG)
plt.close()

# ── E. Message Length Distribution ──
fig, axes = plt.subplots(1, 2, figsize=(12, 5), **FIG_KW)
for ax, feat, title in zip(axes, ['msg_len', 'num_words'], ['Message Length (chars)', 'Word Count']):
    ax.set_facecolor(PANEL)
    for lbl, color in zip(['ham', 'spam'], [NEON[0], NEON[1]]):
        data = df[df['label']==lbl][feat]
        ax.hist(data, bins=40, alpha=0.7, color=color, label=lbl, edgecolor='none')
    ax.set_xlabel(title, color='white'); ax.set_ylabel('Frequency', color='white')
    ax.set_title(title, color='white', fontsize=13)
    ax.tick_params(colors='white'); ax.spines[:].set_color('#333')
    ax.legend(facecolor=PANEL, labelcolor='white', edgecolor='#444')
plt.savefig(os.path.join(REPORT_DIR, 'feature_distribution.png'), dpi=140, bbox_inches='tight', facecolor=BG)
plt.close()

print("    Plots saved → reports/")

# ─────────────────────────────────────────────
# 8. CLASSIFICATION REPORT
# ─────────────────────────────────────────────
report_path = os.path.join(REPORT_DIR, 'classification_report.txt')
with open(report_path, 'w') as f:
    f.write(f"Best Model : {best_name}\n")
    f.write("=" * 50 + "\n")
    f.write(classification_report(y_test, best['y_pred'], target_names=le.classes_))

print(f"\n{'='*60}")
print(f"  FINAL RESULTS — {best_name}")
print(f"{'='*60}")
print(classification_report(y_test, best['y_pred'], target_names=le.classes_))
print(f"  Model saved → {model_path}")
print(f"  Reports    → {REPORT_DIR}/")
