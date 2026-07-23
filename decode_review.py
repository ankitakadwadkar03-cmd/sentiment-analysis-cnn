from tensorflow.keras.datasets import imdb

VOCABULARY_SIZE = 10_000

# Load the encoded IMDB reviews.
(x_train, y_train), (x_test, y_test) = imdb.load_data(
    num_words=VOCABULARY_SIZE
)

# Get the dictionary that maps words to numbers.
word_index = imdb.get_word_index()

# Keras reserves the first few numbers for special purposes.
word_index = {word: index + 3 for word, index in word_index.items()}

word_index["<PAD>"] = 0
word_index["<START>"] = 1
word_index["<UNKNOWN>"] = 2
word_index["<UNUSED>"] = 3

# Reverse the dictionary so numbers map back to words.
reverse_word_index = {
    index: word for word, index in word_index.items()
}

first_review = x_train[0]
first_label = y_train[0]

decoded_review = " ".join(
    reverse_word_index.get(index, "<UNKNOWN>")
    for index in first_review
)

sentiment = "Positive" if first_label == 1 else "Negative"

print("Decoded first review:\n")
print(decoded_review)

print("\nActual sentiment:", sentiment)
print("Number of tokens:", len(first_review))