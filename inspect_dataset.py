from tensorflow.keras.datasets import imdb

# Use only the 10,000 most frequently occurring words.
VOCABULARY_SIZE = 10_000

print("Loading IMDB dataset...")

(x_train, y_train), (x_test, y_test) = imdb.load_data(
    num_words=VOCABULARY_SIZE
)

print("\nDataset loaded successfully!")

print("\nTraining reviews:", len(x_train))
print("Training labels:", len(y_train))

print("Testing reviews:", len(x_test))
print("Testing labels:", len(y_test))

print("\nFirst encoded review:")
print(x_train[0])

print("\nFirst review label:")
print(y_train[0])

print("\nNumber of words in the first review:")
print(len(x_train[0]))