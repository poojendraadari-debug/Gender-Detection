import pandas as pd
import joblib
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

print("Loading dataset...")
df = pd.read_csv('gender_dataset.csv')
X = df['Name']
y = df['Gender']

print("Splitting data...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Vectorizing...")
vectorizer = CountVectorizer(analyzer='char', ngram_range=(1, 3))
X_train_vectorized = vectorizer.fit_transform(X_train)
X_test_vectorized = vectorizer.transform(X_test)

print("Training model...")
model = MultinomialNB()
model.fit(X_train_vectorized, y_train)

print("Making predictions...")
predictions = model.predict(X_test_vectorized)
accuracy = accuracy_score(y_test, predictions)
print(f'Accuracy: {accuracy * 100:.2f}%')

print("Saving model...")
joblib.dump(model, 'gender_model.pkl')
joblib.dump(vectorizer, 'vectorizer.pkl')
print('Model saved successfully!')
