# ==========================================
# 📰 FAKE NEWS DETECTOR - STREAMLIT APP
# ==========================================

import streamlit as st
import pickle

# Load model & vectorizer
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# App title and layout
st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="centered")

st.title("📰 Fake News Detector")
st.write("Enter any news headline or article text below to check if it's **Real or Fake**.")

# User input
text_input = st.text_area("🧾 Paste your news article or headline:")

if st.button("Check News"):
    if text_input.strip() == "":
        st.warning("⚠️ Please enter some text first!")
    else:
        input_tfidf = vectorizer.transform([text_input])
        prediction = model.predict(input_tfidf)[0]

        if prediction == 1:
            st.error("🚨 This news seems **FAKE**.")
        else:
            st.success("✅ This news seems **REAL**.")
