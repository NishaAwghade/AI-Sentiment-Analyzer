
import streamlit as st
import pickle


# Load trained model
with open("sentiment_model.pkl", "rb") as file:
    model = pickle.load(file)

# Load vectorizer
with open("vectorizer.pkl", "rb") as file:
    vectorizer = pickle.load(file)


# Page configuration
st.set_page_config(
    page_title="AI Sentiment Analyzer",
    page_icon="📊",
    layout="centered"
)


# Application heading
st.title("AI-Powered Sentiment Analyzer")

st.write(
    "Analyze text and identify whether the sentiment "
    "is positive, negative, or neutral."
)

st.divider()


# Text input
user_text = st.text_area(
    "Enter your text:",
    placeholder="Example: I really enjoyed this experience!",
    height=150
)


# Analyze button
if st.button("Analyze Sentiment", type="primary"):

    if user_text.strip():

        # Convert text into numerical features
        text_vectorized = vectorizer.transform([user_text])

        # Predict sentiment
        prediction = model.predict(text_vectorized)[0]

        # Calculate model probability
        probabilities = model.predict_proba(text_vectorized)[0]

        confidence = max(probabilities) * 100

        st.divider()

        st.subheader("Analysis Result")

        if prediction == "positive":
            st.success("Positive Sentiment")

        elif prediction == "negative":
            st.error("Negative Sentiment")

        else:
            st.info("Neutral Sentiment")

        st.write(f"**Predicted sentiment:** {prediction.title()}")

        st.write(f"**Model confidence:** {confidence:.2f}%")

        st.progress(float(confidence / 100))

        st.caption(
            "Confidence represents the model's estimated probability, "
            "not a guarantee that the prediction is correct."
        )

    else:
        st.warning("Please enter some text before analyzing.")


# Footer
st.divider()

st.caption("Developed using Python, NLP and Machine Learning.")
