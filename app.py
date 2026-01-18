import streamlit as st
import pandas as pd
from textblob import TextBlob
import joblib
print("✅ Streamlit app loaded")

st.set_page_config(page_title="Fake Review Detector", layout="centered")

st.title("🕵️‍♂️ Fake Review Detector")
st.markdown("Paste any product review below and find out if it's likely fake or genuine.")

# Load your trained model
try:
    model = joblib.load("model.pkl")
except FileNotFoundError:
    st.error("Trained model not found. Please run main.py first to generate model.pkl.")
    st.stop()

# Input box for user review
review = st.text_area("Enter a product review:")

if st.button("Analyze"):
    if not review.strip():
        st.warning("Please enter a review before analyzing.")
    else:
        # Feature extraction
        length = len(review)
        sentiment = TextBlob(review).sentiment.polarity
        exaggerated = 1 if any(word in review.lower() for word in ['best', 'worst', 'amazing', 'terrible', 'awesome']) else 0

        features = pd.DataFrame([[length, sentiment, exaggerated]],
                                columns=['length', 'sentiment', 'exaggerated'])

        # Prediction
        prediction = model.predict(features)[0]
        confidence = model.predict_proba(features)[0][1]

        st.subheader("Result:")
        if prediction == 1:
            st.error(f"❌ Likely Fake Review (Confidence: {confidence:.2f})")
        else:
            st.success(f"✅ Likely Genuine Review (Confidence: {1 - confidence:.2f})")
