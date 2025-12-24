import streamlit as st
from movie_recommender import new_df, recommend

st.set_page_config(page_title="Mere Movie Suggestions", layout="centered")

st.title("🎬 Mere Movie Suggestions")

selected_movie = st.selectbox(
    "Apni pasand ki movie chuno:",
    new_df['title'].values
)

if st.button("Recommend karo"):
    st.write(f"**Aapne chuni hai:** {selected_movie}")
    st.write("**Iske jaisi aur movies ye rahi...**")

    recommendations = recommend(selected_movie)
    for movie in recommendations:
        st.write( movie)
