
# Import required libraries

import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report


# Step 1: Load the dataset

data = pd.read_csv("dataset.csv")

X = data["text"]
y = data["sentiment"]


# Step 2: Split the dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# Step 3: Convert text into numerical features

vectorizer = CountVectorizer()

X_train_vectorized = vectorizer.fit_transform(X_train)
X_test_vectorized = vectorizer.transform(X_test)


# Step 4: Train the machine learning model

model = MultinomialNB()

model.fit(X_train_vectorized, y_train)


# Step 5: Test the model

predictions = model.predict(X_test_vectorized)

accuracy = accuracy_score(y_test, predictions)

print("Model Training Completed!")
print("Accuracy:", accuracy * 100, "%")

print("\nClassification Report:")
print(classification_report(y_test, predictions, zero_division=0))


# Step 6: Save the trained model

with open("sentiment_model.pkl", "wb") as file:
    pickle.dump(model, file)

with open("vectorizer.pkl", "wb") as file:
    pickle.dump(vectorizer, file)

print("\nModel and Vectorizer Saved Successfully!")
