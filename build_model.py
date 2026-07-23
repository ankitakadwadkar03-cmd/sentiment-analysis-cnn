import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import (
    Input,
    Embedding,
    Conv1D,
    GlobalMaxPooling1D,
    Dense,
    Dropout,
)

# Dataset and preprocessing settings
VOCABULARY_SIZE = 10_000
MAX_LENGTH = 250

# Model settings
EMBEDDING_DIMENSION = 128
NUMBER_OF_FILTERS = 128
KERNEL_SIZE = 5

model = Sequential(
    [
        # Each review contains 250 integer tokens.
        Input(shape=(MAX_LENGTH,), name="review_input"),

        # Convert each token into a vector containing 128 values.
        Embedding(
            input_dim=VOCABULARY_SIZE,
            output_dim=EMBEDDING_DIMENSION,
            name="embedding",
        ),

        # Search for useful local patterns in the review.
        Conv1D(
            filters=NUMBER_OF_FILTERS,
            kernel_size=KERNEL_SIZE,
            activation="relu",
            name="convolution",
        ),

        # Keep the strongest result found by every filter.
        GlobalMaxPooling1D(name="global_max_pooling"),

        # Combine the detected features.
        Dense(
            units=64,
            activation="relu",
            name="hidden_layer",
        ),

        # Temporarily turn off 50% of neurons during training.
        Dropout(
            rate=0.5,
            name="dropout",
        ),

        # Produce one probability for positive sentiment.
        Dense(
            units=1,
            activation="sigmoid",
            name="sentiment_output",
        ),
    ],
    name="cnn_sentiment_model",
)
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"],
)
print("\nCNN model created successfully!\n")

model.summary()