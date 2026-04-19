# ============================
# 🎬 Movie Genre Classification Web App
# ============================

import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# ---------------- SESSION STATE ----------------
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if "username" not in st.session_state:
    st.session_state.username = ""

# ---------------- LOAD & TRAIN MODEL ----------------
@st.cache_resource
def load_model():
    try:
        data = pd.read_csv("movies.csv")
    except:
        st.error("❌ movies.csv file not found!")
        return None, None

    X = data['plot']
    y = data['genre']

    vectorizer = TfidfVectorizer(stop_words='english')
    X_vec = vectorizer.fit_transform(X)

    model = MultinomialNB()
    model.fit(X_vec, y)

    return model, vectorizer

model, vectorizer = load_model()

# ---------------- LOGIN PAGE ----------------
def login():
    st.title("🔐 Login Page")
    st.write("Enter your username to continue")

    username = st.text_input("👤 Username")

    if st.button("Login"):
        if username.strip():
            st.session_state.logged_in = True
            st.session_state.username = username
            st.rerun()
        else:
            st.warning("⚠️ Please enter a username")

# ---------------- MAIN APP ----------------
def main_app():
    st.title("🎬 Movie Genre Recommendation System")

    st.write(f"👋 Welcome, **{st.session_state.username}**")

    if st.button("Logout"):
        st.session_state.logged_in = False
        st.rerun()

    st.markdown("---")
    st.subheader("📝 Enter Your Preferences")

    # USER INPUTS
    name = st.text_input("Your Name")

    mood = st.selectbox(
        "Mood",
        ["Exciting", "Funny", "Scary", "Romantic", "Emotional"]
    )

    story = st.selectbox(
        "Story Type",
        ["Superhero", "Love", "Mystery", "Adventure", "Sci-Fi", "War"]
    )

    setting = st.selectbox(
        "Setting",
        ["City", "Space", "Village", "College", "Historical"]
    )

    # PREDICT BUTTON
    if st.button("🎯 Get Recommendation"):

        if name.strip() == "":
            st.warning("⚠️ Please enter your name")
            return

        if model is None:
            st.error("Model not loaded!")
            return

        # Create input text
        user_input = f"A {mood.lower()} {story.lower()} story set in a {setting.lower()}"

        # Prediction
        input_vec = vectorizer.transform([user_input])
        prediction = model.predict(input_vec)[0]

        # ---------------- OUTPUT ----------------
        st.markdown("---")
        st.subheader("📊 Your Details & Result")

        st.write(f"👤 Name: **{name}**")
        st.write(f"😊 Mood: **{mood}**")
        st.write(f"🎭 Story Type: **{story}**")
        st.write(f"🌍 Setting: **{setting}**")

        st.markdown("### 🧠 Generated Story")
        st.info(user_input)

        st.markdown("### 🎬 Recommended Genre")
        st.success(prediction)

# ---------------- ROUTING ----------------
if st.session_state.logged_in:
    main_app()
else:
    login()