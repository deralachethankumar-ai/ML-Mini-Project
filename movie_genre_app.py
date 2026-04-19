import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

st.title("🎬 Movie Genre Recommendation System")

st.markdown("---")
st.subheader("📝 Enter Your Preferences")

# User Inputs
name = st.text_input("Your Name")
mood = st.selectbox("Mood", ["Exciting", "Funny", "Scary", "Romantic", "Emotional"])
story = st.selectbox("Story Type", ["Superhero", "Love", "Mystery", "Adventure", "Sci-Fi", "War"])
setting = st.selectbox("Setting", ["City", "Space", "Village", "College", "Historical"])

# Load dataset
@st.cache_data
def load_data():
    return pd.read_csv("movies.csv")

data = load_data()

X = data['plot']
y = data['genre']

# Vectorization and model
@st.cache_resource
def train_model():
    vectorizer = TfidfVectorizer(stop_words='english')
    X_vec = vectorizer.fit_transform(X)
    model = MultinomialNB()
    model.fit(X_vec, y)
    return model, vectorizer

model, vectorizer = train_model()

# Predict Button
if st.button("🎯 Get Recommendation"):
    if name.strip() == "":
        st.warning("⚠️ Please enter your name")
    else:
        user_input = f"A {mood.lower()} {story.lower()} story set in a {setting.lower()}"
        
        input_vec = vectorizer.transform([user_input])
        prediction = model.predict(input_vec)[0]
        
        st.markdown("---")
        st.subheader("📊 Your Result")
        
        col1, col2 = st.columns(2)
        with col1:
            st.write(f"👤 **{name}**")
            st.write(f"😊 **{mood}**")
            st.write(f"🎭 **{story}**")
            st.write(f"🌍 **{setting}**")
        
        with col2:
            st.markdown("### 🧠 Generated Story")
            st.info(user_input)
            st.markdown("### 🎬 **Recommended Genre**")
            st.success(prediction)
