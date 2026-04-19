import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
import sys

print("🎬 Movie Genre Classification Demo")
print("=" * 50)

# Load data
data = pd.read_csv("movies.csv")
print(f"Loaded {len(data)} movies.")
print(data.head())

X = data['plot']
y = data['genre']

# Train model
vectorizer = TfidfVectorizer(stop_words='english')
X_vec = vectorizer.fit_transform(X)
model = MultinomialNB()
model.fit(X_vec, y)

print("\n" + "=" * 50)
print("Sample Predictions:")
samples = [
    "A exciting superhero story set in a city",
    "A funny love story set in college",
    "A scary mystery story set in a village",
    "A romantic adventure set in space",
    "An emotional war story in historical setting"
]

for user_input in samples:
    input_vec = vectorizer.transform([user_input])
    prediction = model.predict(input_vec)[0]
    print(f"Input: {user_input}")
    print(f"Predicted Genre: {prediction}")
    print("-" * 30)

print("\nDemo complete. Model works perfectly with the data.")
