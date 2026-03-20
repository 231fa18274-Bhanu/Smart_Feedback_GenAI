import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter
import re

from rag.vector_store import create_vector_store
from rag.rag_chain import create_rag_chain

DATA_PATH = "dataset/smart_feedback_dataset_multi_faculty.csv"

df = pd.read_csv(DATA_PATH)

st.set_page_config(page_title="Smart Faculty Evaluation", layout="wide")

st.title("🎓 Smart Feedback & Course Evaluation System")

menu = st.sidebar.selectbox(
    "Navigation",
    [
        "Smart Feedback",
        "Faculty Performance Analysis",
        "Upload Course Document"
    ]
)

# ---------------------------------------------------
# SMART FEEDBACK
# ---------------------------------------------------

if menu == "Smart Feedback":

    st.header("Submit Student Feedback")

    student_id = st.text_input("Student ID")

    course = st.selectbox(
        "Select Course",
        sorted(df["course"].unique())
    )

    faculty_options = df[df["course"] == course]["faculty"].unique()

    faculty = st.selectbox(
        "Select Faculty",
        sorted(faculty_options)
    )

    rating = st.slider("Rating", 1, 5)

    feedback = st.text_area("Write Feedback")

    if st.button("Submit Feedback"):

        new_row = pd.DataFrame({
            "student_id":[student_id],
            "course":[course],
            "faculty":[faculty],
            "rating":[rating],
            "feedback":[feedback]
        })

        new_row.to_csv(
            DATA_PATH,
            mode="a",
            header=False,
            index=False
        )

        st.success("Feedback submitted successfully")

# ---------------------------------------------------
# FACULTY PERFORMANCE ANALYSIS
# ---------------------------------------------------

elif menu == "Faculty Performance Analysis":

    st.header("Faculty Performance Analysis")

    col1, col2 = st.columns(2)

    with col1:

        selected_course = st.selectbox(
            "Select Course",
            sorted(df["course"].unique())
        )

    faculty_options = df[df["course"] == selected_course]["faculty"].unique()

    with col2:

        selected_faculty = st.selectbox(
            "Select Faculty",
            sorted(faculty_options)
        )

    filtered = df[
        (df["course"] == selected_course) &
        (df["faculty"] == selected_faculty)
    ]

    avg_rating = round(filtered["rating"].mean(), 2)

    performance_score = round((avg_rating / 5) * 100, 2)

    total_feedback = len(filtered)

    col1, col2, col3 = st.columns(3)

    col1.metric("Average Rating", avg_rating)
    col2.metric("Performance Score", f"{performance_score}%")
    col3.metric("Total Feedback", total_feedback)

    if performance_score >= 85:
        st.success("Excellent Teaching Performance")

    elif performance_score >= 70:
        st.info("Good Teaching Performance")

    elif performance_score >= 50:
        st.warning("Moderate Teaching Performance")

    else:
        st.error("Needs Improvement")

    st.subheader("Rating Distribution")

    rating_dist = filtered["rating"].value_counts().sort_index()

    fig, ax = plt.subplots(figsize=(4,3))

    ax.bar(rating_dist.index, rating_dist.values)

    st.pyplot(fig)

    st.subheader("Sentiment Distribution")

    positive = len(filtered[filtered["rating"] >= 4])
    neutral = len(filtered[filtered["rating"] == 3])
    negative = len(filtered[filtered["rating"] <= 2])

    sentiment_data = {
        "Positive": positive,
        "Neutral": neutral,
        "Negative": negative
    }

    st.bar_chart(sentiment_data)

    feedback_text = " ".join(filtered["feedback"]).lower()

    st.subheader("Detected Issues")

    issues = []

    if "practical" in feedback_text:
        issues.append("Students need more practical sessions")

    if "example" in feedback_text:
        issues.append("Students request more examples")

    if "assignment" in feedback_text:
        issues.append("Assignments are difficult")

    if "fast" in feedback_text:
        issues.append("Teaching pace is too fast")

    if len(issues) == 0:
        st.write("No major issues detected")

    else:
        for i in issues:
            st.write("•", i)

    st.subheader("Improvement Suggestions")

    suggestions = []

    if "practical" in feedback_text:
        suggestions.append("Increase lab sessions")

    if "assignment" in feedback_text:
        suggestions.append("Provide assignment guidance")

    if "example" in feedback_text:
        suggestions.append("Include more real-world examples")

    if performance_score >= 85:
        suggestions.append("Maintain current teaching methodology")

    for s in suggestions:
        st.write("✔", s)

    st.subheader("Faculty Comparison")

    course_df = df[df["course"] == selected_course]

    faculty_avg = course_df.groupby("faculty")["rating"].mean()

    st.bar_chart(faculty_avg)

# ---------------------------------------------------
# DOCUMENT UPLOAD
# ---------------------------------------------------

elif menu == "Upload Course Document":

    st.header("Upload Course Syllabus")

    uploaded_file = st.file_uploader(
        "Upload syllabus PDF",
        type=["pdf"]
    )

    if uploaded_file:

        with st.spinner("Processing syllabus..."):

            vector_db = create_vector_store(uploaded_file)

            rag_chain = create_rag_chain(vector_db)

        st.success("Document processed successfully")

        query = st.text_input("Ask about course improvements")

        if query:

            answer = rag_chain(query)

            st.write("AI Suggestion")

            st.write(answer)