import streamlit as st
import joblib


# -----------------------------------
# Page Configuration
# -----------------------------------

st.set_page_config(
    page_title="Movie Genre Predictor",
    page_icon="🎬",
    layout="centered"
)


# -----------------------------------
# Load Model and TF-IDF Vectorizer
# -----------------------------------

@st.cache_resource
def load_model():
    model = joblib.load("movie_genre_model.pkl")
    vectorizer = joblib.load("tfidf_vectorizer.pkl")

    return model, vectorizer


model, vectorizer = load_model()


# -----------------------------------
# App Title
# -----------------------------------

st.title("🎬 Movie Genre Predictor")

st.write(
    "Enter a movie title and plot summary, "
    "and the machine learning model will predict its genre."
)


# -----------------------------------
# User Input
# -----------------------------------

title = st.text_input(
    "Movie Title",
    placeholder="Enter movie title..."
)

description = st.text_area(
    "Movie Plot / Description",
    placeholder="Enter the movie plot or description here...",
    height=200
)


# -----------------------------------
# Prediction
# -----------------------------------

if st.button("🎯 Predict Genre"):

    if title.strip() == "" and description.strip() == "":
        st.warning(
            "Please enter a movie title or description."
        )

    else:

        # Combine title and description
        movie_text = (
            title.strip() + " " +
            description.strip()
        )

        # Convert text into TF-IDF features
        movie_tfidf = vectorizer.transform(
            [movie_text]
        )

        # Predict genre
        prediction = model.predict(
            movie_tfidf
        )[0]

        # Display result
        st.success(
            f"🎬 Predicted Genre: **{prediction.title()}**"
        )