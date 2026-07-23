import os
import re

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.utils import pad_sequences


VOCABULARY_SIZE = 10_000
MAX_LENGTH = 250
MODEL_PATH = "sentiment_cnn_model.keras"


# Load the trained model.
print("Loading trained CNN model...")

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully.")


# Load the IMDB word-to-number dictionary.
word_index = imdb.get_word_index()

# Keras reserves:
# 0 for padding
# 1 for start
# 2 for unknown words
# 3 for unused
word_index = {
    word: index + 3
    for word, index in word_index.items()
}


def encode_review(review):
    """
    Convert a written review into the numerical format
    expected by the trained CNN.
    """

    # Convert text to lowercase.
    review = review.lower()

    # Extract words and contractions such as "don't".
    words = re.findall(r"[a-z']+", review)

    # Every review begins with the START token.
    encoded_review = [1]

    for word in words:
        token = word_index.get(word, 2)

        # Words outside our 10,000-word vocabulary
        # are represented by the UNKNOWN token.
        if token >= VOCABULARY_SIZE:
            token = 2

        encoded_review.append(token)

    # Convert the review to exactly 250 positions.
    padded_review = pad_sequences(
        [encoded_review],
        maxlen=MAX_LENGTH,
        padding="post",
        truncating="post",
    )

    return padded_review


def predict_sentiment(review):
    """
    Predict whether a review is positive or negative.
    """

    encoded_review = encode_review(review)

    probability = float(
        model.predict(encoded_review, verbose=0)[0][0]
    )

    if probability >= 0.5:
        sentiment = "Positive"
        confidence = probability
    else:
        sentiment = "Negative"
        confidence = 1 - probability

    return sentiment, confidence, probability


print("\nEnter a movie review.")
print("Type 'exit' to close the program.\n")

while True:
    user_review = input("Review: ").strip()

    if user_review.lower() == "exit":
        print("Program closed.")
        break

    if not user_review:
        print("Please enter a review.\n")
        continue

    sentiment, confidence, probability = predict_sentiment(
        user_review
    )

    print(f"Predicted sentiment: {sentiment}")
    print(f"Confidence: {confidence * 100:.2f}%")
    print(f"Positive probability: {probability:.4f}\n")