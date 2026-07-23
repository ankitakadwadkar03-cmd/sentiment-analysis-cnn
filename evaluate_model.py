import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
from tensorflow.keras.datasets import imdb
from tensorflow.keras.utils import pad_sequences


VOCABULARY_SIZE = 10_000
MAX_LENGTH = 250
MODEL_PATH = "sentiment_cnn_model.keras"


# -----------------------------
# Load the test dataset
# -----------------------------
print("Loading IMDB test data...")

(_, _), (x_test, y_test) = imdb.load_data(
    num_words=VOCABULARY_SIZE
)

x_test = pad_sequences(
    x_test,
    maxlen=MAX_LENGTH,
    padding="post",
    truncating="post",
)

print("Test reviews:", len(x_test))


# -----------------------------
# Load the trained CNN
# -----------------------------
print("\nLoading the trained model...")

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully.")


# -----------------------------
# Generate predictions
# -----------------------------
print("\nGenerating predictions...")

prediction_probabilities = model.predict(
    x_test,
    batch_size=64,
    verbose=1,
).flatten()

# Probability below 0.5 = Negative
# Probability 0.5 or above = Positive
predicted_labels = (
    prediction_probabilities >= 0.5
).astype(int)


# -----------------------------
# Classification report
# -----------------------------
print("\nClassification Report:\n")

print(
    classification_report(
        y_test,
        predicted_labels,
        target_names=["Negative", "Positive"],
        digits=4,
    )
)


# -----------------------------
# Confusion matrix
# -----------------------------
matrix = confusion_matrix(
    y_test,
    predicted_labels,
)

print("Confusion Matrix:")
print(matrix)


# Create a results folder if it does not exist.
os.makedirs("results", exist_ok=True)

display = ConfusionMatrixDisplay(
    confusion_matrix=matrix,
    display_labels=["Negative", "Positive"],
)

display.plot(values_format="d")

plt.title("CNN Sentiment Analysis Confusion Matrix")
plt.tight_layout()
plt.savefig(
    "results/confusion_matrix.png",
    dpi=300,
)
plt.show()

print(
    "\nConfusion matrix saved as "
    "results/confusion_matrix.png"
)