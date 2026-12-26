"""The whole project on one page.  Run: streamlit run web.py"""
import os
import tempfile

import joblib
import streamlit as st

import play
from features import extract

ICONS = {"Happy": "😄", "Sad": "😢", "Angry": "🔥", "Calm": "🌿"}
STYLE = """<style>
.stApp{background:url("data:image/svg+xml,%3Csvg%20xmlns%3D%27http%3A//www.w3.org/2000/svg%27%20width%3D%27320%27%20height%3D%27320%27%3E%3Cg%20stroke%3D%27white%27%20stroke-opacity%3D%27.07%27%3E%3Cpath%20d%3D%27M0%20120H320%27/%3E%3Cpath%20d%3D%27M0%20132H320%27/%3E%3Cpath%20d%3D%27M0%20144H320%27/%3E%3Cpath%20d%3D%27M0%20156H320%27/%3E%3Cpath%20d%3D%27M0%20168H320%27/%3E%3C/g%3E%3Cg%20fill-opacity%3D%27.16%27%3E%3Ctext%20x%3D%2730%27%20y%3D%2770%27%20font-size%3D%2748%27%20fill%3D%27%23f472b6%27%3E%E2%99%AA%3C/text%3E%3Ctext%20x%3D%27150%27%20y%3D%27100%27%20font-size%3D%2762%27%20fill%3D%27%2360a5fa%27%3E%E2%99%AB%3C/text%3E%3Ctext%20x%3D%27260%27%20y%3D%2755%27%20font-size%3D%2740%27%20fill%3D%27%2334d399%27%3E%E2%99%A9%3C/text%3E%3Ctext%20x%3D%2780%27%20y%3D%27250%27%20font-size%3D%2756%27%20fill%3D%27%23a78bfa%27%3E%E2%99%AC%3C/text%3E%3Ctext%20x%3D%27230%27%20y%3D%27280%27%20font-size%3D%2744%27%20fill%3D%27%23fbbf24%27%3E%E2%99%AA%3C/text%3E%3Ctext%20x%3D%27190%27%20y%3D%27210%27%20font-size%3D%2770%27%20fill%3D%27%23f9a8d4%27%3E%F0%9D%84%9E%3C/text%3E%3C/g%3E%3C/svg%3E"),linear-gradient(135deg,#0f0c29,#302b63,#24243e);color:#fff}
.hero{text-align:center;margin-bottom:18px}
.hero h1 span{background:linear-gradient(90deg,#f472b6,#60a5fa,#34d399);
   -webkit-background-clip:text;-webkit-text-fill-color:transparent}
.hero p{font-size:19px;color:#d1d5db}
.card{background:rgba(255,255,255,.09);border:1px solid rgba(255,255,255,.18);
   border-radius:16px;padding:14px;margin-bottom:12px;transition:.25s}
.card:hover{transform:translateY(-5px);border-color:#f472b6}
</style>"""


@st.cache_resource
def load_models():
    return joblib.load("genre.pkl"), joblib.load("mood.pkl")


@st.cache_data(show_spinner="Reading the song...")
def classify(data, suffix):
    genre_model, mood_models = load_models()
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
        f.write(data)
    try:
        features = extract(f.name)[0]
    finally:
        os.remove(f.name)
    valence = float(mood_models["valence"].predict([features])[0])
    arousal = float(mood_models["arousal"].predict([features])[0])
    return str(genre_model.predict([features])[0]), valence, arousal


def mood_name(valence, arousal):
    """DEAM ratings run from 1 to 9, so 5 is the middle."""
    if arousal >= 5:
        return "Happy" if valence >= 5 else "Angry"
    return "Calm" if valence >= 5 else "Sad"


def main():
    st.set_page_config(page_title="Song Recommender & Play-Along", page_icon="🎧", layout="wide")
    st.markdown(STYLE, unsafe_allow_html=True)
    st.markdown('<div class="hero"><h1>🎧 <span>Song Recommender &amp; Play-Along Studio</span> 🎸</h1>'
                '<p>Get songs recommended for your mood, discover their genre, '
                'and learn to play them.</p></div>', unsafe_allow_html=True)
    files = st.file_uploader("Drop your songs here", type=["mp3", "wav"],
                             accept_multiple_files=True)
    if not files:
        st.info("Upload a few songs to discover their mood and learn to play them.")
        return

    songs = {}
    for f in files:
        title = os.path.splitext(f.name)[0]
        genre, valence, arousal = classify(f.getvalue(), os.path.splitext(f.name)[1])
        songs[title] = {"file": f, "genre": genre, "valence": valence,
                        "arousal": arousal, "mood": mood_name(valence, arousal)}

    moods = ["All"] + sorted({s["mood"] for s in songs.values()})
    wanted = st.radio("How do you want to feel?", moods, horizontal=True)
    shown = [t for t, s in songs.items() if wanted in ("All", s["mood"])]
    cols = st.columns(3)
    for i, title in enumerate(shown):
        s = songs[title]
        safe = title.replace("<", "").replace(">", "")
        cols[i % 3].markdown(
            f'<div class="card"><h3>{ICONS[s["mood"]]} {s["mood"]}</h3>'
            f'<b>{safe}</b><br>{s["genre"]}</div>', unsafe_allow_html=True)

    with st.expander("🗺️ Mood map"):
        st.scatter_chart([{"song": t, "positive": s["valence"], "energy": s["arousal"],
                           "mood": s["mood"]} for t, s in songs.items()],
                         x="positive", y="energy", color="mood", size=200)

    title = st.selectbox("🎵 Pick a song to explore", shown)
    song = songs[title]
    learn, about, similar = st.tabs(["🎸 Play it", "📖 About", "✨ Similar songs"])

    with about:
        play.show_about(title)

    with similar:
        others = sorted((t for t in songs if t != title), key=lambda t:
                        (songs[t]["valence"] - song["valence"]) ** 2
                        + (songs[t]["arousal"] - song["arousal"]) ** 2)
        if not others:
            st.write("Upload more songs to get suggestions.")
        for t in others[:3]:
            st.write(f"{ICONS[songs[t]['mood']]} **{t}** ({songs[t]['genre']})")

    with learn:
        data, name = song["file"].getvalue(), song["file"].name
        tempo, timeline, drums, beats = play.analyse(data, os.path.splitext(name)[1])
        verified = play.load_verified(title)
        timeline = verified or timeline
        st.caption(f"About {tempo:.0f} BPM. "
                   + ("Verified chords." if verified else "Estimated chords."))
        mime = "audio/wav" if name.lower().endswith(".wav") else "audio/mpeg"
        play.live_player(data, mime, timeline,
                         play.drum_bars(drums, beats) if drums else [])


main()
