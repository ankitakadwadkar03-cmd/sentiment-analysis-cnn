# CNN-Based Sentiment Analysis

## Project Overview

This project implements a sentiment-analysis system using a Convolutional Neural Network, or CNN. The model classifies English movie reviews as either positive or negative.

The model was trained and evaluated using the IMDB movie-review dataset provided by TensorFlow and Keras.

## Objective

The main objectives of this project are:

* To understand sentiment analysis and Natural Language Processing.
* To preprocess textual data for neural-network training.
* To build a one-dimensional CNN for text classification.
* To evaluate the model using different performance metrics.
* To predict the sentiment of custom movie reviews.

## Dataset

The project uses the IMDB movie-review dataset.

The dataset contains:

* 25,000 training reviews
* 25,000 testing reviews
* Two sentiment classes

Labels:

* `0` represents a negative review.
* `1` represents a positive review.

Only the 10,000 most frequently occurring words are used.

## Text Preprocessing

The IMDB reviews are already converted into numerical tokens.

The following preprocessing steps are applied:

1. Load the numerical movie reviews.
2. Limit the vocabulary to 10,000 words.
3. Pad or truncate every review to 250 tokens.
4. Use zero as the padding value.

This ensures that every review has the same input length.

## CNN Architecture

The model contains the following layers:

1. Input layer
2. Embedding layer
3. One-dimensional convolution layer
4. Global max-pooling layer
5. Dense hidden layer
6. Dropout layer
7. Sigmoid output layer

### Model Configuration

* Vocabulary size: 10,000
* Maximum review length: 250
* Embedding dimension: 128
* CNN filters: 128
* Kernel size: 5
* Hidden neurons: 64
* Dropout rate: 0.5
* Output classes: 2

## Training Configuration

The model uses:

* Adam optimizer
* Binary cross-entropy loss
* Accuracy as the main training metric
* Batch size of 64
* Maximum of 10 epochs
* Early stopping based on validation loss

Early stopping restores the parameters from the epoch with the lowest validation loss.

## Final Results

The trained CNN achieved:

* Test accuracy: 87.84%
* Test loss: 0.2832
* Negative-class F1-score: 87.78%
* Positive-class F1-score: 87.90%

The final confusion matrix was:

| Actual sentiment | Predicted negative | Predicted positive |
| ---------------- | -----------------: | -----------------: |
| Negative         |             10,919 |              1,581 |
| Positive         |              1,458 |             11,042 |

The results indicate that the model performs similarly on both positive and negative reviews.

## Project Files

* `inspect_dataset.py` — loads and examines the IMDB dataset
* `decode_review.py` — converts encoded reviews back into readable text
* `preprocess_data.py` — pads and truncates movie reviews
* `build_model.py` — defines and compiles the CNN architecture
* `train_model.py` — trains, evaluates and saves the CNN
* `evaluate_model.py` — generates detailed evaluation metrics
* `predict_sentiment.py` — predicts custom movie-review sentiment
* `sentiment_cnn_model.keras` — saved trained model
* `requirements.txt` — required Python packages
* `results/` — graphs and confusion-matrix image

## How to Run the Project

### 1. Create a virtual environment

```powershell
python -m venv .venv
```

### 2. Activate the virtual environment

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install the required libraries

```powershell
python -m pip install -r requirements.txt
```

### 4. Train the model

```powershell
python train_model.py
```

### 5. Evaluate the model

```powershell
python evaluate_model.py
```

### 6. Predict a custom review

```powershell
python predict_sentiment.py
```

## Example Predictions

### Negative review

```text
The story was boring and the acting was terrible.
```

Output:

```text
Predicted sentiment: Negative
```

### Positive review

```text
This movie was brilliant, emotional and beautifully acted.
```

Output:

```text
Predicted sentiment: Positive
```

## Limitations

The model performs well on direct positive and negative statements but may struggle with:

* Sarcasm
* Mixed opinions
* Very short reviews
* Unknown words
* Reviews in languages other than English
* Sentiment from domains other than movie reviews

For example, the sarcastic sentence:

```text
Best movie ever. I especially loved the part where it finally ended.
```

may be incorrectly classified as positive because the CNN detects strong positive phrases such as “best movie ever” and “loved.”

## Future Enhancements

Possible improvements include:

* Adding a Streamlit web interface
* Comparing the CNN with LSTM and BERT models
* Training on larger and more diverse datasets
* Supporting multiple languages
* Improving sarcasm detection
* Performing hyperparameter tuning
* Deploying the model as a web application

## Technologies Used

* Python
* TensorFlow
* Keras
* NumPy
* Matplotlib
* Scikit-learn
* NLTK
* Visual Studio Code

## Run the Streamlit Web Application

Start the application using:

```powershell
python -m streamlit run app.py

## Conclusion

This project demonstrates how a CNN can be applied to Natural Language Processing. The model successfully learns local textual patterns associated with positive and negative movie reviews.

Early stopping helped reduce overfitting, and the final model achieved balanced performance across both sentiment classes. The project also demonstrates that high confidence does not always mean that a prediction is correct, especially for sarcastic or context-dependent reviews.
