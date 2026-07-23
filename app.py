import os
import re

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import streamlit as st
import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.utils import pad_sequences


# -----------------------------------
# Project configuration
# -----------------------------------
VOCABULARY_SIZE = 10_000
MAX_LENGTH = 250
MODEL_PATH = "sentiment_cnn_model.keras"


# -----------------------------------
# Page configuration
# -----------------------------------
st.set_page_config(
    page_title="CNN Sentiment Analysis",
    page_icon="🎬",
    layout="centered",
)


# -----------------------------------
# Load model only once
# -----------------------------------
@st.cache_resource
def load_sentiment_model():
    return tf.keras.models.load_model(MODEL_PATH)


# -----------------------------------
# Prepare IMDB vocabulary
# -----------------------------------
@st.cache_resource
def load_word_index():
    original_word_index = imdb.get_word_index()

    return {
        word: index + 3
        for word, index in original_word_index.items()
    }


# -----------------------------------
# Convert text into numerical tokens
# -----------------------------------
def encode_review(review, word_index):
    review = review.lower()

    # Keep English words and contractions.
    words = re.findall(r"[a-z']+", review)

    # Token 1 represents the beginning of a review.
    encoded_review = [1]

    for word in words:
        token = word_index.get(word, 2)

        # Token 2 represents an unknown word.
        if token >= VOCABULARY_SIZE:
            token = 2

        encoded_review.append(token)

    padded_review = pad_sequences(
        [encoded_review],
        maxlen=MAX_LENGTH,
        padding="post",
        truncating="post",
    )

    return padded_review


# -----------------------------------
# Generate sentiment prediction
# -----------------------------------
def predict_sentiment(review, model, word_index):
    encoded_review = encode_review(
        review,
        word_index,
    )

    positive_probability = float(
        model.predict(
            encoded_review,
            verbose=0,
        )[0][0]
    )

    if positive_probability >= 0.5:
        sentiment = "Positive"
        confidence = positive_probability
    else:
        sentiment = "Negative"
        confidence = 1 - positive_probability

    return sentiment, confidence, positive_probability


# -----------------------------------
# Load required resources
# -----------------------------------
try:
    model = load_sentiment_model()
    word_index = load_word_index()
except Exception as error:
    st.error(
        "The trained model could not be loaded. "
        "Make sure sentiment_cnn_model.keras is in the project folder."
    )
    st.exception(error)
    st.stop()


# -----------------------------------
# Web interface
# -----------------------------------
st.title("🎬 CNN Sentiment Analysis")

st.write(
    "Enter an English movie review and the trained CNN will "
    "classify it as positive or negative."
)

review = st.text_area(
    "Movie review",
    height=180,
    placeholder=(
        "Example: The story was interesting and "
        "the performances were excellent."
    ),
)

predict_button = st.button(
    "Predict Sentiment",
    type="primary",
    use_container_width=True,
)


# -----------------------------------
# Display result
# -----------------------------------
if predict_button:
    if not review.strip():
        st.warning("Please enter a movie review.")

    else:
        sentiment, confidence, positive_probability = predict_sentiment(
            review,
            model,
            word_index,
        )

        st.subheader("Prediction Result")

        if sentiment == "Positive":
            st.success(f"Positive sentiment — {confidence * 100:.2f}% confidence")
        else:
            st.error(f"Negative sentiment — {confidence * 100:.2f}% confidence")

        st.progress(int(confidence * 100))

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Positive probability",
                f"{positive_probability * 100:.2f}%",
            )

        with col2:
            st.metric(
                "Negative probability",
                f"{(1 - positive_probability) * 100:.2f}%",
            )

        with st.expander("Important limitation"):
            st.write(
                "The model was trained on English IMDB movie reviews. "
                "It may give incorrect predictions for sarcasm, mixed "
                "opinions, other languages, or non-movie text."
            )