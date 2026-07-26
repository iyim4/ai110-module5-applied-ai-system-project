# 🎵 Music Recommender Simulation

## Project Summary

> Welcome to **Musixplore 2.0**, a music recommender system with RAG-powered Natural Language Explanations!
>
> New Features:
> - natural language queries: ask about your music taste or why a song was recommended, in english!
> - streamlit app UI
> - expanded music library for more explorations
> 

Musixplore 1.0 Features:

- Represent songs and a user "taste profile" as data
- Uses cosine similarit to turn that data into recommendations
- Recommends new and different songs for the exploratory listener!


View all features on the [model card here.](./model_card.md)

---

## How The System Works

Real recommendation systems like Youtube or Spotify use a combination of media details and the user consumption history to suggest new content. For songs, this is usually features like genre, mood, and artist to analyze the "vibe" of the song.

- Each song has attributes like artist, genre, mood, energy, tempo, danceability.
- The User Profile contains basic information about the user and a list of the most recently listend-to songs.
- The Recommender system uses a weighted cosine simliarity scoring algorithm to compute scores for each song, based on the user's "most average" song vector, which is calculated using the user's most recently listened-to songs.

### Architechture Overview

- Data is loaded from songs.csv and descriptions.csv into the SongLibrary
- Users add songs they like
- Recommender uses user history to suggest the most similar songs
 
[View the full architecture diagram here](./diagrams/architecture.mmd)

## Getting Started

### Setup

1. Create a virtual environment (optional but recommended):

   ```bash
   python -m venv .venv
   source .venv/bin/activate      # Mac or Linux
   .venv\Scripts\activate         # Windows

2. Install dependencies

```bash
pip install -r requirements.txt
```

3. Run the app:

```bash
python -m src.main
```

### Running Tests

Run the starter tests with:

```bash
pytest
```

You can add more tests in `tests/test_rec.py`.

---

## Sample Recommendation Output

User Profile: name="Poppy", favorite_genre="pop", favorite_mood="energetic", target_energy="high", likes_acoustic=False
```
Top 3 recommendations:

1. Gym Hero - Max Pulse
  Matches your favorite genre: pop
  Low acousticness matches your preference

2. Sunrise City - Neon Echo
  Matches your favorite genre: pop
  Low acousticness matches your preference

3. Midnight Coding - LoRoom
  Recommended based on song's popularity in the song library. Listen to more songs to get better recommendations!

Poppy just listened to Gym Hero
Poppy just listened to Sunrise City
Poppy just listened to Midnight Coding

Top 3 recommendations:

1. Midnight Coding - LoRoom
  Genre matches your listening history: lofi
  Mood matches your listening history: chill
  Energy level matches your history
  Tempo matches your history
  Valence matches your history
  Danceability matches your history

2. Library Rain - Paper Lanterns
  Genre matches your listening history: lofi
  Mood matches your listening history: chill
  Valence matches your history
  Danceability matches your history

3. Sunrise City - Neon Echo
  Matches your favorite genre: pop
  Energy level matches your history
  Tempo matches your history
  Valence matches your history
  Danceability matches your history
  Low acousticness matches your preference
```
---

## Design Decisions

For the AI feature extension, I added RAG with recommended song explanations into a prose/human readable format

In addition, I also plan to add a simple GUI thorugh a streamlit app to make it easier for users.

## Experiments I Tried

I tried tuning weights (AKA hyperparameter tuning). Find results in the [tests folder](./tests/)
- double genre and triple mood was better than double energy and half genre, the latter which had more of a "filter bubble" effect
- final decision: double genre, double mood, 1.2x energy for a balanced approach
- The data set had a high average energy score, so the users who liked high energy had better recommendatiaons

## Limitations and Risks

- This system works better on larger datasets with a wider variety of songs. Cosine Similarity in general needs more data than 10 entries.
- Data is not language. I could only support 2 categorical values (genre, mood) for the scope of this project. An idea for the future is to factor more categorical, such as the artist or time era.

## Reflection
[**Model Card**](model_card.md)

Write 1 to 2 paragraphs here about what you learned:

- about how recommenders turn data into predictions
- about where bias or unfairness could show up in systems like this


- I love recommender systems, and am glad I can "show what I know": in-class concepts actually being used outside of class!
- Garbage in, garbage out: your system is only limited by your data. In this case, my system suffers from a small dataset size (10 entries) which would be a stretch goal to add

## UML Class Diagram
```mermaid
classDiagram
    class Song {
        -song_id: str
        -id_num: int
        -title: str
        -artist: str
        -genre: str
        -mood: str
        -energy: float
        -tempo_bpm: float
        -valence: float
        -danceability: float
        -acousticness: float
        -vector: ndarray
        +to_dict() dict
        +to_display_dict() dict
    }

    class UserProfile {
        -user_id: int
        -name: str
        -history: deque[int]
        -favorite_genre: str
        -favorite_mood: str
        -target_energy: float
        -likes_acoustic: bool
        +__init__(user_id, name, favorite_genre, favorite_mood, target_energy, likes_acoustic)
        +add_to_history(song_name: str, song_id: int)
    }

    class SongLibrary {
        -songs: dict[int, Song]
        -genres: list[str]
        -moods: list[str]
        -song_df: DataFrame
        -avg_vector: ndarray
        -feature_index: dict[str, int]
        +__init__(csv_filename: str)
        -_load(csv_path: str)
    }

    class Recommender {
        -library: SongLibrary
        -weights: ndarray
        -weights_dict: dict
        +__init__(lib: SongLibrary, weights: dict)
        -_build_weights_vector(lib: SongLibrary) ndarray
        +similarity(song_a: Song, song_b: Song) float
        +top_k_similar(song_a: Song, k: int) list[Song]
        +top_k_similar_vec(song_vec: ndarray, k: int, user_profile: UserProfile) list[Song]
        +recommend(user_profile: UserProfile, k: int) list[Song]
        -_avg_history_vec(user_profile: UserProfile) ndarray
        +explain_recommendation(user_profile: UserProfile, song: Song) str
    }

    class System {
        -library: SongLibrary
        -users: dict[int, UserProfile]
        -recommender: Recommender
        -next_user_id: int
        +__init__(csv_filename: str, debug: bool)
        +add_user(name: str, favorite_genre: str, favorite_mood: str, target_energy, likes_acoustic: bool) UserProfile
        +get_recommendations(user_id: int, k: int) list[Song]
        +display_song(song_id: int) dict
        +format_str_vector(vector: ndarray) str
    }

    %% Composition (strong ownership, whole responsible for part lifecycle)
    System "1" *-- "1" SongLibrary : owns
    System "1" *-- "1" Recommender : owns
    SongLibrary "1" *-- "1..*" Song : creates & owns
    Recommender "1" *-- "1" SongLibrary : owns reference to

    %% Aggregation (weak ownership, part can exist independently)
    System "1" o-- "1..*" UserProfile : manages

    %% Association (via song history)
    UserProfile "1" --> "0..*" Song : references via history
```