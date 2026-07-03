import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load FAQ data
data = pd.read_csv("faq.csv")

questions = data["Question"]
answers = data["Answer"]

# Convert questions into vectors
vectorizer = TfidfVectorizer()
question_vectors = vectorizer.fit_transform(questions)

# Streamlit UI
st.title("🤖 FAQ Chatbot")

user_question = st.text_input("Ask a Question")

if st.button("Get Answer"):

    if user_question.strip() == "":
        st.warning("Please enter a question.")

    else:
        user_vector = vectorizer.transform([user_question])
        similarity = cosine_similarity(user_vector, question_vectors)

        index = similarity.argmax()

        st.subheader("Answer")
        st.success(answers[index])