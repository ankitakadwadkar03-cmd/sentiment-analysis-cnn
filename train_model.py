import os
import matplotlib.pyplot as plt
from tensorflow.keras.callbacks import EarlyStopping

# Reduce unnecessary TensorFlow information messages.
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.datasets import imdb
from tensorflow.keras.layers import (
    Input,
    Embedding,
    Conv1D,
    GlobalMaxPooling1D,
    Dense,
    Dropout,
)
from tensorflow.keras.utils import pad_sequences


# -----------------------------
# Project settings
# -----------------------------
VOCABULARY_SIZE = 10_000
MAX_LENGTH = 250
EMBEDDING_DIMENSION = 128
NUMBER_OF_FILTERS = 128
KERNEL_SIZE = 5

EPOCHS = 10
BATCH_SIZE = 64


# -----------------------------
# Load the dataset
# -----------------------------
print("Loading IMDB dataset...")

(x_train, y_train), (x_test, y_test) = imdb.load_data(
    num_words=VOCABULARY_SIZE
)

print("Dataset loaded successfully.")


# -----------------------------
# Pad all reviews
# -----------------------------
print("Preprocessing reviews...")

x_train = pad_sequences(
    x_train,
    maxlen=MAX_LENGTH,
    padding="post",
    truncating="post",
)

x_test = pad_sequences(
    x_test,
    maxlen=MAX_LENGTH,
    padding="post",
    truncating="post",
)

print("Training shape:", x_train.shape)
print("Testing shape:", x_test.shape)


# -----------------------------
# Build the CNN
# -----------------------------
model = Sequential(
    [
        Input(shape=(MAX_LENGTH,), name="review_input"),

        Embedding(
            input_dim=VOCABULARY_SIZE,
            output_dim=EMBEDDING_DIMENSION,
            name="embedding",
        ),

        Conv1D(
            filters=NUMBER_OF_FILTERS,
            kernel_size=KERNEL_SIZE,
            activation="relu",
            name="convolution",
        ),

        GlobalMaxPooling1D(name="global_max_pooling"),

        Dense(
            units=64,
            activation="relu",
            name="hidden_layer",
        ),

        Dropout(
            rate=0.5,
            name="dropout",
        ),

        Dense(
            units=1,
            activation="sigmoid",
            name="sentiment_output",
        ),
    ],
    name="cnn_sentiment_model",
)


# -----------------------------
# Compile the model
# -----------------------------
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"],
)


# -----------------------------
# Train the model
# -----------------------------
print("\nStarting model training...\n")
early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=1,
    restore_best_weights=True,
    verbose=1,
)
history = model.fit(
    x_train,
    y_train,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_split=0.2,
    callbacks=[early_stopping],
    verbose=1,
)# -----------------------------
# Plot training results
# -----------------------------
os.makedirs("results", exist_ok=True)

epochs_completed = range(
    1,
    len(history.history["accuracy"]) + 1,
)

# Accuracy graph
plt.figure()

plt.plot(
    epochs_completed,
    history.history["accuracy"],
    marker="o",
    label="Training Accuracy",
)

plt.plot(
    epochs_completed,
    history.history["val_accuracy"],
    marker="o",
    label="Validation Accuracy",
)

plt.title("CNN Training and Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.xticks(epochs_completed)
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    "results/accuracy_graph.png",
    dpi=300,
)

plt.close()


# Loss graph
plt.figure()

plt.plot(
    epochs_completed,
    history.history["loss"],
    marker="o",
    label="Training Loss",
)

plt.plot(
    epochs_completed,
    history.history["val_loss"],
    marker="o",
    label="Validation Loss",
)

plt.title("CNN Training and Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.xticks(epochs_completed)
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    "results/loss_graph.png",
    dpi=300,
)

plt.close()

print("\nTraining graphs saved in the results folder.")

# -----------------------------
# Evaluate using test reviews
# -----------------------------
print("\nEvaluating model on unseen test reviews...")

test_loss, test_accuracy = model.evaluate(
    x_test,
    y_test,
    verbose=1,
)

print(f"\nTest loss: {test_loss:.4f}")
print(f"Test accuracy: {test_accuracy * 100:.2f}%")


# -----------------------------
# Save the trained model
# -----------------------------
model.save("sentiment_cnn_model.keras")

print("\nModel saved as sentiment_cnn_model.keras")
print("Training completed successfully!")