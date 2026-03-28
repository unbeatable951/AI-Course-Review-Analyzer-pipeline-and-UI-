from flask import Flask, request, jsonify
import pickle
import pandas as pd

from course_review_analyzer import (
    analyze_course,
    preprocess_dataframe,
    load_real_data
)

app = Flask(__name__)

# ─────────────────────────────
# LOAD MODEL + DATA
# ─────────────────────────────
model = pickle.load(open("sentiment_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

df = load_real_data()
df = preprocess_dataframe(df)

# ─────────────────────────────
# HOME ROUTE
# ─────────────────────────────
@app.route("/")
def home():
    return jsonify({"message": "Course Review Analyzer API Running 🚀"})

# ─────────────────────────────
# ANALYZE ROUTE (POST + GET)
# ─────────────────────────────
@app.route("/analyze", methods=["GET", "POST"])
def analyze():

    # 👉 Handle GET (browser test)
    if request.method == "GET":
        return jsonify({
            "message": "Use POST request with JSON: {'course_name': 'your course'}"
        })

    # 👉 Handle POST (actual logic)
    data = request.get_json()

    course_name = data.get("course_name")

    if not course_name:
        return jsonify({"error": "Course name required"}), 400

    summary = analyze_course(course_name, df, model, vectorizer)

    return jsonify(summary)

# ─────────────────────────────
# RUN SERVER
# ─────────────────────────────
if __name__ == "__main__":
    app.run(debug=True)