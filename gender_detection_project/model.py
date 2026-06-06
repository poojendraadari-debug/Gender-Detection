import pandas as pd
import joblib

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline

# Load dataset

df = pd.read_csv('gender_dataset.csv')

# Input and output

X = df['Name']
y = df['Gender']
# Train test split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Vectorizer

vectorizer = CountVectorizer(analyzer='char', ngram_range=(1, 3))

# Transform names

X_train_vectorized = vectorizer.fit_transform(X_train)
X_test_vectorized = vectorizer.transform(X_test)
# Classification model

model = MultinomialNB()

# Train model

model.fit(X_train_vectorized, y_train)

# Prediction

predictions = model.predict(X_test_vectorized)

# Accuracy

accuracy = accuracy_score(y_test, predictions)

print(f'Accuracy: {accuracy * 100:.2f}%')
# Save model

joblib.dump(model, 'gender_model.pkl')
joblib.dump(vectorizer, 'vectorizer.pkl')

print('Model saved successfully!')