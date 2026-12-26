"""Run: streamlit run app.py"""
import os
import tempfile
import joblib
import librosa
import numpy as np
import pandas as pd
import streamlit as st
from features import extract


def mood_name(valence, arousal):
    """DEAM ratings go from 1 to 9, so 5 is the middle."""
    if arousal >= 5:
        return "Happy" if valence >= 5 else "Angry/Tense"
    return "Calm" if valence >= 5 else "Sad"


@st.cache_resource
def load(name):
    return joblib.load(name) if os.path.exists(name) else None


@st.cache_data
def analyse(data, suffix):
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(data)
    try:
        vector, info = extract(f.name)
        y, sr = librosa.load(f.name, duration=30)
        mel = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=sr), ref=np.max)
    finally:
        os.remove(f.name)
    return vector, info, (np.flipud(mel) + 80) / 80


st.title("Music Mood & Genre Intelligence")
genre_model, mood_models = load("genre.pkl"), load("mood.pkl")
if genre_model is None:
    st.warning("Run train_genre.py first to get genre predictions.")
if mood_models is None:
    st.warning("Run train_mood.py first to get mood predictions.")

files = st.file_uploader("Upload songs", type=["wav", "mp3"], accept_multiple_files=True)
rows = []
for file in files or []:
    try:
        vector, info, picture = analyse(file.getvalue(), os.path.splitext(file.name)[1])
    except Exception as error:
        st.error(f"Could not read {file.name}: {error}")
        continue
    row = {"song": file.name, **info, "genre": "?", "mood": "?"}
    if genre_model is not None:
        row["genre"] = genre_model.predict([vector])[0]
    if mood_models is not None:
        v = mood_models["valence"].predict([vector])[0]
        a = mood_models["arousal"].predict([vector])[0]
        row["mood"] = mood_name(v, a)
    rows.append(row)
    with st.expander(file.name):
        st.audio(file.getvalue())
        st.image(picture, caption="Mel spectrogram", use_container_width=True)

if rows:
    table = pd.DataFrame(rows)
    st.dataframe(table, hide_index=True)
    st.subheader("Playlist")
    mood = st.selectbox("Pick a mood", ["Happy", "Calm", "Sad", "Angry/Tense"])
    playlist = table[table["mood"] == mood].sort_values("tempo")
    if playlist.empty:
        st.info("No uploaded song has this mood.")
    else:
        st.dataframe(playlist, hide_index=True)
        st.download_button("Download playlist", playlist.to_csv(index=False), "playlist.csv")
