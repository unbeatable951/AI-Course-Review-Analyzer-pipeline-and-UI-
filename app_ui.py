import streamlit as st
import requests

st.title("🎓 AI Course Review Analyzer")
st.write("Analyze course sentiment using Machine Learning")

# ─────────────────────────────
# INPUT
# ─────────────────────────────
course_name = st.text_input("Enter Course Name:")

# ─────────────────────────────
# BUTTON
# ─────────────────────────────
if st.button("Analyze Course"):

    if course_name:

        # 🔥 CALL FLASK API
        try:
            response = requests.post(
                "http://127.0.0.1:5000/analyze",
                json={"course_name": course_name}
            )

            data = response.json()

            # ─────────────────────────────
            # DISPLAY RESULTS
            # ─────────────────────────────
            st.subheader("📊 Results")

            st.write("### Sentiment:", data["overall"])
            st.write("**Positive %:**", data["positive_%"])
            st.write("**Total Reviews:**", data["total_reviews"])
            st.write("**Course:**", data["course"])

            st.write("### 🔍 Top Keywords")
            st.write(", ".join(data["top_keywords"]))

        except Exception as e:
            st.error("Error connecting to Flask API. Make sure Flask is running.")

    else:
        st.warning("Please enter a course name")