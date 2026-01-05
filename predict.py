# Import required libraries
import numpy as np
from tensorflow.keras.models import load_model
from sklearn.feature_extraction.text import TfidfVectorizer
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download NLTK data if not already downloaded
nltk.download('stopwords')
nltk.download('wordnet')

# Load the saved LSTM model
model = load_model('lstm_model.h5')  # Replace with the correct path if saved elsewhere

# Load the TF-IDF Vectorizer used during training
# Assuming you saved the vectorizer during training
import pickle

with open('tfidfvectorizer.pkl', 'rb') as file:
    tfidf_vectorizer = pickle.load(file)

# Selected features from training
with open('selected_features.pkl', 'rb') as file:
    selected_features = pickle.load(file)

# Define preprocessing function
lemmatizer = WordNetLemmatizer()

def preprocess_text(text):
    text = re.sub(r'\W', ' ', str(text))  # Remove non-word characters
    text = text.lower()  # Convert to lowercase
    text = re.sub(r'\s+[a-zA-Z]\s+', ' ', text)  # Remove single characters
    text = re.sub(r'\s+', ' ', text)  # Remove multiple spaces
    words = text.split()
    words = [lemmatizer.lemmatize(word) for word in words if word not in stopwords.words('english')]
    return ' '.join(words)

# Define a function to make predictions on new data
def predict_sample_input( full_text, model, tfidf_vectorizer, selected_features):
    # Combine the input data
    combined_input =  full_text
    # Preprocess the text
    combined_input_cleaned = preprocess_text(combined_input)
    # Transform text using the TF-IDF vectorizer
    sample_tfidf = tfidf_vectorizer.transform([combined_input_cleaned]).toarray()
    # Select important features
    sample_selected = sample_tfidf[:, selected_features]
    # Reshape for LSTM input
    sample_reshaped = sample_selected.reshape(sample_selected.shape[0], sample_selected.shape[1], 1)
    # Make prediction
    prediction = model.predict(sample_reshaped)
    return (prediction > 0.5).astype(int)[0][0]

# Example inputs for prediction
sample_full_text = "Mosquito, Tick Populations Unchecked Amid COVID-19 this website is using a security service to protect itself from online attacks .. "
# Make prediction
output = predict_sample_input(sample_full_text, model, tfidf_vectorizer, selected_features)
prediction = 'FAKE' if output == 1 else 'REAL'

print("Prediction:", prediction)
