from tensorflow.keras.datasets import imdb
from tensorflow.keras.utils import pad_sequences

# Keep only the 10,000 most frequently used words.
VOCABULARY_SIZE = 10_000

# Every review will contain exactly 250 token positions.
MAX_LENGTH = 250

print("Loading the IMDB dataset...")

(x_train, y_train), (x_test, y_test) = imdb.load_data(
    num_words=VOCABULARY_SIZE
)

print("Dataset loaded successfully.")

# Store the original length before padding.
original_length = len(x_train[0])

# Pad short reviews and truncate long reviews.
x_train_padded = pad_sequences(
    x_train,
    maxlen=MAX_LENGTH,
    padding="post",
    truncating="post",
    value=0,
)

x_test_padded = pad_sequences(
    x_test,
    maxlen=MAX_LENGTH,
    padding="post",
    truncating="post",
    value=0,
)

print("\nBefore preprocessing:")
print("Length of the first review:", original_length)

print("\nAfter preprocessing:")
print("Length of the first review:", len(x_train_padded[0]))

print("\nTraining-data shape:", x_train_padded.shape)
print("Testing-data shape:", x_test_padded.shape)

print("\nLast 40 positions of the first padded review:")
print(x_train_padded[0][-40:])

padding_count = (x_train_padded[0] == 0).sum()
print("\nNumber of padding zeros in the first review:", padding_count)

print("\nFirst review label:", y_train[0])