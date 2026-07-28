"""Streamlit app for the Music Recommender Simulation."""

import streamlit as st
from MusixploreSystem import System


def init_system():
    """Initialize the recommender system."""
    if "system" not in st.session_state:
        st.session_state.system = System(
            songs_csv_filename="songs2.csv",
            descriptions_csv_filename="descriptions.csv",
            debug=False
        )
    return st.session_state.system


def init_user():
    """Initialize user session state."""
    if "user" not in st.session_state:
        st.session_state.user = None
    if "recommendations" not in st.session_state:
        st.session_state.recommendations = []


def main():
    st.set_page_config(page_title="Musixplore 2.0", layout="wide")
    st.title("🎵 Musixplore 2.0")
    st.markdown("*A music recommender system with AI-powered explanations*")

    system = init_system()
    init_user()

    # Sidebar for user setup
    with st.sidebar:
        st.header("User Profile")

        with st.form("user_form"):
            name = st.text_input("Your Name", value="User" if st.session_state.user is None else st.session_state.user.name)

            genres = sorted(system.library.genres)
            genre_idx = genres.index(st.session_state.user.favorite_genre) if st.session_state.user else 0
            favorite_genre = st.selectbox("Favorite Genre", genres, index=genre_idx)

            moods = sorted(system.library.moods)
            mood_idx = moods.index(st.session_state.user.favorite_mood) if st.session_state.user else 0
            favorite_mood = st.selectbox("Favorite Mood", moods, index=mood_idx)

            target_energy = st.slider("Target Energy Level", 0.0, 1.0, 0.7)
            likes_acoustic = st.checkbox("I like acoustic music", value=False if st.session_state.user is None else st.session_state.user.likes_acoustic)

            if st.form_submit_button("Create Profile"):
                st.session_state.user = system.add_user(
                    name=name,
                    favorite_genre=favorite_genre,
                    favorite_mood=favorite_mood,
                    target_energy=target_energy,
                    likes_acoustic=likes_acoustic
                )
                st.session_state.recommendations = []
                st.rerun()

    if st.session_state.user is None:
        st.info("👈 Create a user profile in the sidebar to get started!")
        return

    user = st.session_state.user

    # Main content area
    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("📚 Your Listening History")
        if user.history:
            for song_id in user.history:
                song = system.library.songs[song_id]
                st.text(f"🎵 {song.title}\n{song.artist}")
        else:
            st.info("No songs in history yet.")

    with col2:
        st.subheader("💿 Recommended For You")

        if st.button("Get Recommendations", use_container_width=True):
            st.session_state.recommendations = system.get_recommendations(user.user_id, k=3)
            # Reset all explanation toggles and cached explanations
            for i in range(1, 4):
                st.session_state[f"show_explanation_{i}"] = False
                st.session_state.pop(f"explanation_{i}", None)
            st.rerun()

        if st.session_state.recommendations:
            for i, song in enumerate(st.session_state.recommendations, 1):
                with st.container(border=True):
                    col_info, col_action = st.columns([3, 1])

                    with col_info:
                        st.markdown(f"**{i}. {song.title}**")
                        st.caption(f"{song.artist} • {song.genre} • {song.mood}")

                        details = f"Energy: {song.energy:.0%} | Tempo: {int(song.tempo_bpm)} BPM | Danceability: {song.danceability:.0%}"
                        st.caption(details)

                    with col_action:
                        if st.button("ℹ️ Why?", key=f"explain_{i}", use_container_width=True):
                            st.session_state[f"show_explanation_{i}"] = not st.session_state.get(f"show_explanation_{i}", False)

                    # Show explanation if toggled
                    if st.session_state.get(f"show_explanation_{i}", False):
                        if f"explanation_{i}" not in st.session_state:
                            with st.spinner("Loading explanation..."):
                                st.session_state[f"explanation_{i}"] = system.recommender.explain_recommendation_ai(user, song)
                        st.markdown(f"*{st.session_state[f'explanation_{i}']}*")

                    # Add to history button
                    if st.button("Add to History", key=f"add_{i}", use_container_width=True):
                        user.add_to_history(song.title, song.id_num)
                        st.success(f"Added '{song.title}' to your history!")


if __name__ == "__main__":
    main()
