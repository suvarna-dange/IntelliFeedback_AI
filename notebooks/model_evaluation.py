import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from pathlib import Path

# Load Dataset
file_path = Path(__file__).resolve().parents[1] / "data" / "student_feedback.csv"

data = pd.read_csv(file_path)

# Data Preprocessing
data["feedback"] = data["feedback"].str.lower().str.strip()
data["sentiment"] = data["sentiment"].str.strip()

X = data["feedback"]
y = data["sentiment"]

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Convert Text into Numerical Features
vectorizer = CountVectorizer(ngram_range=(1, 2))

X_train_vector = vectorizer.fit_transform(X_train)
X_test_vector = vectorizer.transform(X_test)

# Train Model
model = MultinomialNB()
model.fit(X_train_vector, y_train)

# Prediction
y_pred = model.predict(X_test_vector)

# Model Evaluation
print("\n===== MODEL EVALUATION =====")

print("\nAccuracy:")
print(accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nModel Evaluation Completed Successfully!")