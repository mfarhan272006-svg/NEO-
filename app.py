import streamlit as st
import pickle
import re


tfidf = pickle.load(open('vectorizer.pkl', 'rb'))
model = pickle.load(open('model.pkl', 'rb'))


def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text.strip()


st.title("SMS Spam Detector")
input_sms = st.text_area("Enter message", placeholder="E.g., Free entry to win or Hey, how are you?")

if st.button('Predict'):
    if input_sms:
        processed = preprocess_text(input_sms)
        vec = tfidf.transform([processed])
        result = model.predict(vec)[0]
        if result == 1:
            st.header("Spam")
        else:
            st.header("Not Spam")
    else:
        st.warning("Enter a message")