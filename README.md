# 🎓 AI Course Review Analyzer

Analyze course sentiment using Machine Learning + Full Stack (Flask + Streamlit)

---

## 🚀 Project Overview

This project is an **AI-powered Course Review Analyzer** that uses **Natural Language Processing (NLP)** to analyze course reviews and determine overall sentiment.

It combines:
- 🧠 Machine Learning (TF-IDF + Logistic Regression)
- 🌐 Flask (Backend API)
- 🎨 Streamlit (Frontend UI)

---

## ⚙️ Features

- 🔍 Analyze sentiment by **Course Name**
- 🌐 Analyze reviews using **Course URL (simulated)**
- 📊 Displays:
  - Overall Sentiment (5-level system)
  - Positive %
  - Total Reviews
  - Top Keywords
- 🧠 Smart improvements:
  - Neutral sentiment handling using probability
  - Keyword extraction for explainability

---

## 🧠 ML Pipeline

Text → Cleaning → TF-IDF Vectorization → Logistic Regression → Prediction

### Key Components:

**Preprocessing**
- Lowercasing
- Removing punctuation, URLs, numbers
- Stopword removal (NLTK)

**Vectorization**
- TF-IDF (unigrams + bigrams)
- Max features: 10,000

**Model**
- Logistic Regression
- Class balancing applied

---

## 📊 Sentiment Levels

| Positive % | Label |
|------------|------|
| ≥ 85%      | Very Positive |
| 65–85%     | Positive |
| 45–65%     | Mixed |
| 25–45%     | Mostly Negative |
| < 25%      | Negative |

---

## ▶️ How to Run

### 1️⃣ Clone the repo
```bash
git clone https://github.com/unbeatable951/AI-Course-Review-Analyzer-pipeline-and-UI-
cd AI-Course-Review-Analyzer-pipeline-and-UI-
