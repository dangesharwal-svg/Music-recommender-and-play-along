"""Start the whole project.  Run: streamlit run main.py"""
import streamlit as st

page = st.navigation([
    st.Page("app.py", title="Music Recommender", default=True),
    st.Page("play.py", title="Learn a Song"),
])
page.run()
