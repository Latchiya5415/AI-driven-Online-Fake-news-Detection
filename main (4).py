# Import necessary libraries
import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import chi2
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import SGD
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from googletrans import Translator

# Initialize the translator
translator = Translator()

# Download NLTK data
nltk.download('stopwords')

# Step 1: Load Dataset
df = pd.read_csv('raw_df.csv')

# Ensure the column `full_text` exists and replace missing values with empty strings
df['full_text'] = df['full_text'].fillna('')


# Calculate text length before preprocessing
df['length_raw'] = df['full_text'].apply(lambda x: len(str(x).split()))

# Calculate text length after preprocessing
df['length_cleaned'] = df['full_text'].apply(lambda x: len(str(x).split()))

# Plotting text length distribution
plt.figure(figsize=(12, 6))
sns.histplot(df['length_raw'], kde=True, color='blue', label='Before Preprocessing', bins=30)
sns.histplot(df['length_cleaned'], kde=True, color='green', label='After Preprocessing', bins=30)
plt.title('Text Length Distribution Before and After Preprocessing', fontsize=16)
plt.xlabel('Number of Words')
plt.ylabel('Frequency')
plt.legend()
plt.grid(alpha=0.3)
plt.show()

# Step 2: Preprocess Text Data
lemmatizer = WordNetLemmatizer()

def preprocess_text(text):
    text = re.sub(r'\W', ' ', str(text))  # Remove non-word characters
    text = text.lower()  # Convert to lowercase
    text = re.sub(r'\s+[a-zA-Z]\s+', ' ', text)  # Remove single characters
    text = re.sub(r'\s+', ' ', text)  # Remove multiple spaces
    words = text.split()
    words = [lemmatizer.lemmatize(word) for word in words if word not in stopwords.words('english')]
    return ' '.join(words)

# Apply preprocessing to the full text
df['cleaned_full_text'] = df['full_text'].apply(preprocess_text)

# Step 3: Split Dataset
X = df['cleaned_full_text']  # Features
y = df['label']  # Target

# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 4: Feature Extraction with TF-IDF  (Term Frequency-Inverse Document Frequency)
tfidf_vectorizer = TfidfVectorizer(max_features=5000)  # Use top 5000 features
X_train_tfidf = tfidf_vectorizer.fit_transform(X_train).toarray()
X_test_tfidf = tfidf_vectorizer.transform(X_test).toarray()

# Step 5: Feature Selection Using Chi-Squared
chi2_scores, _ = chi2(X_train_tfidf, y_train)
selected_features = np.argsort(chi2_scores)[-3000:]

X_train_selected = X_train_tfidf[:, selected_features]
X_test_selected = X_test_tfidf[:, selected_features]

# Step 6: Reshape Data for LSTM
X_train_reshaped = X_train_selected.reshape(X_train_selected.shape[0], X_train_selected.shape[1], 1)
X_test_reshaped = X_test_selected.reshape(X_test_selected.shape[0], X_test_selected.shape[1], 1)

# Step 7: Build LSTM Model
model = Sequential([
    LSTM(128, activation='tanh', input_shape=(X_train_reshaped.shape[1], 1), return_sequences=True),
    Dropout(0.2),
    LSTM(64, activation='tanh'),
    Dropout(0.2),
    Dense(1, activation='sigmoid')  # Sigmoid for binary classification
])

# Compile the model using SGD optimizer
sgd = SGD(learning_rate=0.01, momentum=0.9)
model.compile(optimizer=sgd, loss='binary_crossentropy', metrics=['accuracy'])

# Step 8: Train the Model
history = model.fit(X_train_reshaped, y_train, epochs=20, batch_size=32, validation_split=0.2)

# Step 9: Evaluate the Model
y_pred = (model.predict(X_test_reshaped) > 0.5).astype("int32")

# Print Classification Report
print("Classification Report:\n", classification_report(y_test, y_pred))

# Calculate Accuracy, Precision, Recall, and F1-Score
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

precision = precision_score(y_test, y_pred, zero_division=1)
recall = recall_score(y_test, y_pred, zero_division=1)
f1 = f1_score(y_test, y_pred, zero_division=1)

print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1-Score: {f1:.4f}")

# Step 10: Visualizations
# Word Cloud Visualization
all_text = ' '.join(df['cleaned_full_text'])
wordcloud = WordCloud(width=800, height=400, background_color='white').generate(all_text)
plt.figure(figsize=(10, 6))
plt.imshow(wordcloud, interpolation='bilinear')
plt.axis('off')
plt.title('Word Cloud for Most Frequent Terms', fontsize=16)
plt.show()


# Class Distribution Visualization
plt.figure(figsize=(8, 6))
sns.countplot(x='label', data=df, palette="coolwarm")
plt.title('Class Distribution', fontsize=16)
plt.xlabel('Label')
plt.ylabel('Count')
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.show()

#Top N Words by TF-IDF Scores
tfidf_df = pd.DataFrame(tfidf_vectorizer.idf_, index=tfidf_vectorizer.get_feature_names_out(), columns=["idf_weights"])
top_words = tfidf_df.sort_values(by=["idf_weights"], ascending=False).head(20)
plt.figure(figsize=(10, 6))
sns.barplot(x=top_words.idf_weights, y=top_words.index, palette="magma")
plt.title("Top 20 Words by TF-IDF Scores", fontsize=16)
plt.xlabel("IDF Weight")
plt.ylabel("Words")
plt.show()

#ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_pred)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(10, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.title('Receiver Operating Characteristic (ROC) Curve', fontsize=16)
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.legend(loc="lower right", fontsize=12)
plt.grid(alpha=0.3)
plt.show()


# Step 10: Visualizations
import matplotlib.pyplot as plt
import seaborn as sns

# Metrics Bar Plot
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
values = [accuracy, precision, recall, f1]

plt.figure(figsize=(10, 6))
sns.barplot(x=metrics, y=values, palette="viridis")
plt.ylim(0, 1)
plt.title('Model Performance Metrics', fontsize=16)
plt.ylabel('Score')
plt.xlabel('Metrics')
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
for i, v in enumerate(values):
    plt.text(i, v + 0.02, f"{v:.2f}", ha='center', fontsize=12)
plt.show()

# Training and Validation Accuracy Line Plot
plt.figure(figsize=(10, 6))
plt.plot(history.history['accuracy'], label='Training Accuracy', marker='o', linestyle='-')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy', marker='o', linestyle='--')
plt.title('Training and Validation Accuracy Over Epochs', fontsize=16)
plt.xlabel('Epochs', fontsize=12)
plt.ylabel('Accuracy', fontsize=12)
plt.legend(fontsize=12)
plt.grid(alpha=0.3)
plt.show()

# Training and Validation Loss Line Plot
plt.figure(figsize=(10, 6))
plt.plot(history.history['loss'], label='Training Loss', marker='o', linestyle='-')
plt.plot(history.history['val_loss'], label='Validation Loss', marker='o', linestyle='--')
plt.title('Training and Validation Loss Over Epochs', fontsize=16)
plt.xlabel('Epochs', fontsize=12)
plt.ylabel('Loss', fontsize=12)
plt.legend(fontsize=12)
plt.grid(alpha=0.3)
plt.show()


# Save the model
model.save('lstm_model.h5')

import pickle

# Save TfidfVectorizer
with open('tfidfvectorizer.pkl', 'wb') as file:
    pickle.dump(tfidf_vectorizer, file)

# Save Selected Features
with open('selected_features.pkl', 'wb') as file:
    pickle.dump(selected_features, file)

print("TfidfVectorizer and model saved successfully!")

# Predict on a sample input
def predict_sample_input(full_text, model, tfidf_vectorizer, selected_features):
    combined_input =  full_text
    combined_input_cleaned = preprocess_text(combined_input)
    sample_tfidf = tfidf_vectorizer.transform([combined_input_cleaned]).toarray()
    sample_selected = sample_tfidf[:, selected_features]
    sample_reshaped = sample_selected.reshape(sample_selected.shape[0], sample_selected.shape[1], 1)
    prediction = model.predict(sample_reshaped)
    return (prediction > 0.5).astype(int)[0][0]


sample_full_text = """Turning Patients Prone Helps Fight COVID-19 this website is using a security service to protect itself from online attacks .. """
# Input text
text = sample_full_text

# Check if the text is already in English
if translator.detect(text).lang == "en":
    print(text)  # No need to translate
else:
    translated_text = translator.translate(text, src="auto", dest="en")
    print(translated_text.text)  # Translate to English
output  = predict_sample_input(text, model, tfidf_vectorizer, selected_features)
prediction = ['FAKE' if output == 1 else 'REAL']
print(prediction )

from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Step 9: Evaluate the Model
y_pred_probs = model.predict(X_test_reshaped)  # Predicted probabilities
y_pred = (y_pred_probs > 0.5).astype("int32")  # Binary predictions

# Print Classification Report
print("Classification Report:\n", classification_report(y_test, y_pred))

# Calculate Accuracy, Precision, Recall, and F1-Score
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=1)
recall = recall_score(y_test, y_pred, zero_division=1)
f1 = f1_score(y_test, y_pred, zero_division=1)

print(f"Accuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1-Score: {f1:.4f}")

# Calculate MSE, MAE, and R² scores
mse = mean_squared_error(y_test, y_pred_probs)
mae = mean_absolute_error(y_test, y_pred_probs)
r2 = r2_score(y_test, y_pred_probs)

print(f"Mean Squared Error (MSE): {mse:.4f}")
print(f"Mean Absolute Error (MAE): {mae:.4f}")
print(f"R² Score: {r2:.4f}")

# Visualizing Regression Metrics
regression_metrics = ['MSE', 'MAE', 'R²']
regression_values = [mse, mae, r2]

plt.figure(figsize=(10, 6))
sns.barplot(x=regression_metrics, y=regression_values, palette="coolwarm")
plt.title('Regression Metrics for Classification Probabilities', fontsize=16)
plt.ylabel('Values')
plt.xlabel('Metrics')
for i, v in enumerate(regression_values):
    plt.text(i, v + 0.01, f"{v:.4f}", ha='center', fontsize=12)
plt.grid(alpha=0.3)
plt.show()


