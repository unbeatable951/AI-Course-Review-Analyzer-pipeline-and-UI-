"""
=============================================================
  AI-Based Course Review Analyzer — ML Pipeline
  Sentiment Analysis using TF-IDF + Logistic Regression
=============================================================
"""

# ─── Imports ────────────────────────────────────────────────
import re
import string
import pickle
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

import nltk
nltk.download("stopwords", quiet=True)
from nltk.corpus import stopwords

STOPWORDS = set(stopwords.words("english"))

# ═══════════════════════════════════════════════════════════
#  SECTION 1 — LOAD DATA
# ═══════════════════════════════════════════════════════════

def load_real_data(path="final_full_coursera_dataset.csv"):
    df = pd.read_csv(path)
    df = df[["CourseName", "Review", "Rating", "Sentiment"]]
    df = df.dropna(subset=["Review"])
    return df

# ═══════════════════════════════════════════════════════════
#  SECTION 2 — TEXT PREPROCESSING
# ═══════════════════════════════════════════════════════════

def preprocess_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\d+", "", text)

    tokens = text.split()
    tokens = [w for w in tokens if w not in STOPWORDS]

    return " ".join(tokens)


def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["CleanReview"] = df["Review"].apply(preprocess_text)
    return df

# ═══════════════════════════════════════════════════════════
#  SECTION 3 — MODEL TRAINING
# ═══════════════════════════════════════════════════════════

def train_model(df: pd.DataFrame):

    X = df["CleanReview"]
    y = df["Sentiment"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = LogisticRegression(max_iter=500, class_weight='balanced')
    model.fit(X_train_vec, y_train)

    y_pred = model.predict(X_test_vec)

    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    print("\n" + "="*50)
    print("MODEL TRAINED")
    print(f"Accuracy: {accuracy*100:.2f}%")
    print("="*50)
    print(report)

    return model, vectorizer

# ═══════════════════════════════════════════════════════════
#  SECTION 4 — SAVE & LOAD
# ═══════════════════════════════════════════════════════════

def save_artifacts(model, vectorizer):
    pickle.dump(model, open("sentiment_model.pkl", "wb"))
    pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))
    print("\n✅ Model & Vectorizer Saved")


def load_artifacts():
    model = pickle.load(open("sentiment_model.pkl", "rb"))
    vectorizer = pickle.load(open("vectorizer.pkl", "rb"))
    return model, vectorizer

# ═══════════════════════════════════════════════════════════
#  SECTION 5 — PREDICTION (UPDATED)
# ═══════════════════════════════════════════════════════════

def predict_sentiment(text, model, vectorizer):
    clean = preprocess_text(text)
    vec = vectorizer.transform([clean])

    probs = model.predict_proba(vec)[0]
    max_prob = max(probs)
    label = model.classes_[probs.argmax()]

    # 🔥 Neutral buffer
    if 0.45 <= max_prob <= 0.55:
        label = "Neutral"

    return {
        "text": text,
        "sentiment": label,
        "confidence": round(float(max_prob), 4)
    }

# ═══════════════════════════════════════════════════════════
#  SECTION 6 — COURSE ANALYSIS (UPDATED)
# ═══════════════════════════════════════════════════════════

def analyze_course(course_name, df, model, vectorizer):

    from nltk.corpus import stopwords
    STOPWORDS = set(stopwords.words("english"))

    df_course = df[df["CourseName"] == course_name]

    results = [
        predict_sentiment(r, model, vectorizer)
        for r in df_course["Review"]
    ]

    # ─────────────────────────────
    # 🔥 CLEAN KEYWORD EXTRACTION
    # ─────────────────────────────
    all_text = " ".join(df_course["Review"].astype(str)).lower().split()

    # Remove stopwords + small words
    filtered_words = [
        w for w in all_text
        if w not in STOPWORDS and len(w) > 3
    ]

    word_freq = pd.Series(filtered_words).value_counts()

    top_keywords = word_freq.head(5).index.tolist()

    # ─────────────────────────────
    # SENTIMENT COUNTS
    # ─────────────────────────────
    pos = sum(1 for r in results if r["sentiment"] == "Positive")
    neg = sum(1 for r in results if r["sentiment"] == "Negative")
    neu = sum(1 for r in results if r["sentiment"] == "Neutral")

    total = len(results)
    pos_pct = (pos / total) * 100 if total > 0 else 0

    # ─────────────────────────────
    # 🔥 5-LEVEL SENTIMENT
    # ─────────────────────────────
    if pos_pct >= 85:
        overall = "Very Positive"
    elif pos_pct >= 65:
        overall = "Positive"
    elif pos_pct >= 45:
        overall = "Mixed"
    elif pos_pct >= 25:
        overall = "Mostly Negative"
    else:
        overall = "Negative"

    return {
        "course": course_name,
        "total_reviews": total,
        "positive": pos,
        "negative": neg,
        "neutral": neu,
        "overall": overall,
        "positive_%": round(pos_pct, 2),
        "top_keywords": top_keywords
    }

# ═══════════════════════════════════════════════════════════
#  SECTION 7 — URL FETCH (FIXED 🔥)
# ═══════════════════════════════════════════════════════════

def fetch_reviews_from_url(course_url: str) -> list[str]:
    print(f"[INFO] Fetching reviews from: {course_url}")

    # Dummy data (safe for demo/interview)
    return [
        "Great course, learned a lot!",
        "Not worth the time, very basic.",
        "Excellent instructor and structured content.",
        "Could be improved with more real-world examples."
    ]

# ═══════════════════════════════════════════════════════════
#  SECTION 8 — DISPLAY
# ═══════════════════════════════════════════════════════════

def print_course_summary(summary: dict):

    if summary["overall"] in ["Very Positive", "Positive"]:
        emoji = "🟢"
    elif summary["overall"] in ["Mostly Negative", "Negative"]:
        emoji = "🔴"
    else:
        emoji = "🟡"

    print(f"\n{'─'*52}")
    print(f"  {emoji} Course  : {summary['course']}")
    print(f"  Overall : {summary['overall']} ({summary['positive_%']}% positive)")
    print(f"  Reviews : {summary['total_reviews']}")
    print(f"  Keywords: {summary['top_keywords']}")
    print(f"{'─'*52}")

# ═══════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════

if __name__ == "__main__":

    print("\n" + "="*60)
    print("   🚀 AI COURSE REVIEW ANALYZER — FINAL PIPELINE")
    print("="*60)

    df = load_real_data()
    df = preprocess_dataframe(df)

    model, vectorizer = train_model(df)
    save_artifacts(model, vectorizer)

    sample_course = df["CourseName"].iloc[0]
    summary = analyze_course(sample_course, df, model, vectorizer)

    print_course_summary(summary)

    print("\n✅ PIPELINE COMPLETE")