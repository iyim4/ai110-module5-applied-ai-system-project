# 🎵 Music Recommender Simulation

## Project Summary

![Musixplore showing recommendations with AI explanations](assets/Musixplore_app.png)

> Welcome to **Musixplore 2.0**, a music recommender system with RAG-powered Natural Language Explanations!
>
> New Features:
> - natural language queries: ask about your music taste or why a song was recommended, in english!
> - streamlit app UI - visual interface to reach a broad audience
> - expanded music library for more explorations
> 


View all features on the [model card here.](./model_card.md)

#### Previous Features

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
- The user can get customized RAG-augmented natural language explanations for why a song was recommended.

### Recommendation Algorithm

The system computes an average "taste profile" vector from a user's listening history with **recency weighting** — the most recently heard song gets weight 1, the second most recent gets 1/2, the third gets 1/3, etc. This gives recent listening behavior more influence on recommendations. The recommender then finds songs most similar to this average vector using weighted cosine similarity, where genre and energy features receive higher weights to prevent "filter bubble" effects.

**Song Filtering:** Already-heard songs are excluded from recommendations by default. If there aren't enough new songs remaining, the system rotates in the best-scored previously-heard songs to maintain k results.

### AI Explanations (RAG-Augmented)

When a user has heard at least 3 songs, the system uses **Google Gemini API** to generate natural language explanations via Retrieval-Augmented Generation:

1. **Mood Bridging Logic:** The explanation compares the recommended song's mood to the user's listening history:
    - **Same Direction** (e.g., "Upbeat" vs "Empowered"): Connects additively with shared energy
    - **Opposing** (e.g., "Romantic" vs "Empowered"): Finds a shared musical element (tempo, rhythm, danceability) to bridge the mood difference
    - **No Shared Element:** Honestly states the mood difference without forcing a connection

2. **Fallback Chain:** If AI explanation fails or user is "cold start" (< 3 songs):
    - Uses a deterministic matching to user favorites explanation

3. **Deterministic Context:** The LLM receives structured data including:
   - Song attributes (genre, mood, energy, tempo, valence, danceability, acousticness)
   - Genre and mood descriptions from the library
   - Most similar song from user's history
   - Feature matches against user preferences

### Architechture Overview

- Data is loaded from songs.csv and descriptions.csv into the SongLibrary
- Users add songs they like
- Recommender uses user history to suggest the most similar songs
- Recommender uses text descriptions of song qualities to generate an explanation

[View the full architecture diagram at the bottom of this page](#uml-class-diagram)

## Getting Started

### Setup

1. Create a virtual environment (optional but recommended):

    ```bash
    python -m venv .venv
    source .venv/bin/activate      # Mac or Linux
    .venv\Scripts\activate         # Windows
    ```
    
2. Install dependencies

    ```bash
    pip install -r requirements.txt
    ```

3. Configure API Keys (for AI Explanations)

    To use the AI-powered natural language explanations, you'll need a Google Gemini API key:

    1. Get an API key from [Google AI Studio](https://aistudio.google.com/app/apikey)
    2. Create a `.env` file in the project root:
        ```
        GEMINI_API_KEY="your_api_key_here"
        GEMINI_MODEL="gemini-2.0-flash"
        ```
    
    **Note:** Without API keys, the system will fall back to simple deterministic explanations (still functional, just less natural-sounding).

4. Run the App or Script

    Run the **app**:
    ```bash
    python -m streamlit run src/app.py
    ```
    Run the **script**:
    ```bash
    python src/main.py
    ```
    - or `python .\\src\\main.py`

### Running Tests

Run all tests with:

```bash
pytest
```

Run a specific test file:
```bash
pytest tests/test_rec.py          # Test recommendation system with different user profiles
pytest tests/test_ai.py           # Test AI explanation generation and user creation
```

**Test Coverage:**

- **`test_rec.py`** - Tests the core recommendation engine with three user profiles (Pop Fan, Lofi Fan, Rock Fan). Verifies that:
  - Users are created with correct preferences
  - Recommendations change after listening to songs
  - Deterministic explanations are generated

- **`test_ai.py`** - Tests AI-powered explanations and core system functionality:
  - User creation with specified preferences (name, genre, mood, energy, acoustic preference)
  - Song history tracking and validation
  - Recommendation generation (k=3 songs)
  - AI explanation generation and non-emptiness
  - Song attribute validation

---

## Project Structure

```
ai110-module5-applied-ai-system-project/
├── data/                          # Song and description CSV files
│   ├── songs.csv                  # Smaller song dataset (10 songs)
│   ├── songs2.csv                 # Expanded song dataset (27 songs)
│   └── descriptions.csv           # Genre and mood descriptions
├── src/                           # Source code
│   ├── main.py                    # CLI script to test the system
│   ├── app.py                     # Streamlit web interface
│   ├── MusixploreSystem.py        # System orchestrator (Song Library + Recommender + Users)
│   ├── recommender.py             # Recommendation engine with AI explanations
│   ├── SongLibrary.py             # Song collection and feature vectors
│   └── UserProfile.py             # User preferences and listening history
├── tests/                         # Test files
│   ├── test_rec.py                # Core recommendation system tests
│   └── test_ai.py                 # AI explanation generation tests
├── _cache/                        # Cached CSV data (auto-generated)
│   ├── songs2.csv.pkl
│   └── descriptions.csv.pkl
├── .env                           # API keys (create this file - see Setup above)
└── requirements.txt               # Python dependencies
```

### Data Files

**songs.csv / songs2.csv**
- Columns: `title`, `artist`, `year`, `genre`, `mood`, `energy`, `tempo_bpm`, `valence`, `danceability`, `acousticness`
- `songs.csv` contains 10 songs (starter dataset)
- `songs2.csv` contains 27 songs (expanded for better recommendations)
- Features are normalized to [0, 1] range for similarity calculations

**descriptions.csv**
- Contains human-readable descriptions of each genre and mood
- Used by the RAG system to enrich AI explanations
- Format: `name`, `type` (genre/mood), `description`

**_cache/ directory**
- Auto-generated pickle files for faster loading
- Rebuilds automatically if CSV files are modified
- Safe to delete; will be regenerated on next run

---

## Sample Recommendation Output using RAG-based AI Explanations

User Profile: name="Poppy", favorite_genre="pop", favorite_mood="energetic", target_energy="high", likes_acoustic=False
```
Song Recommender System initialization complete! Happy Listening!
Added user: Poppy (ID: 0)
Preferences: Pop, Upbeat mood
History:  Rolling in the Deep, Somebody That I Used to Know, Truly Madly Deeply
Top 3 recommendations:

1. Uptown Funk
  Explanation:  You're going to love "Uptown Funk" by Mark Ronson feat. Bruno Mars because it shares the same upbeat mood and pop genre as your favorite tracks like "Rolling in the Deep." It also matches your listening history with its high energy, mid tempo, and low acousticness, delivering that bright, polished production and catchy melodies you usually enjoy.
2. Shape of You
  Explanation:  Even though "Shape of You" has a light, bouncy, and playful mood compared to the bolder, empowered feel of "Rolling in the Deep", both tracks share a matching mid tempo and high energy that keeps you moving. You'll also love how this song fits your favorite pop genre, featuring the same bright, polished production and catchy hooks that instantly stick in your head.
3. Girls Like You
  Explanation:  You might notice a shift from the empowered, high-energy vibe of "Rolling in the Deep" to the warm, romantic mood of "Girls Like You," but they share a matching fast tempo and high danceability that keep your listening session flowing smoothly. Because you enjoy the bright, polished production of the pop genre with its low acousticness, this track fits right in with your favorite music style.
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

## System Behaviors and Edge Cases

**Cold Start Problem:** Users with fewer than 3 songs in history receive simplified explanations (matching favorite genre/mood only) rather than AI-generated ones. Once they've listened to 3+ songs, AI explanations become available.

**Song Rotation:** When all non-heard songs have been recommended, the system will rotate in songs from the user's history to maintain k recommendations. This ensures users always get k results.

**API Failures:** If the Gemini API is unavailable or fails, the system gracefully falls back to deterministic explanations without crashing.

**Feature Normalization:** All numeric features (energy, tempo, valence, etc.) are normalized to [0, 1] range before similarity calculations.

---

## Limitations and Risks

- This system works better on larger datasets with a wider variety of songs. Cosine Similarity in general needs more data than 10 entries.
- Data is not language. I could only support 2 categorical values (genre, mood) for the scope of this project. An idea for the future is to factor more categorical, such as the artist or time era.
- Requires external API (Google Gemini) for AI explanations; without API key, falls back to simpler explanations.
- Small dataset (27 songs max) limits recommendation diversity and can lead to similar recommendations if user listens to songs in the same genre repeatedly.

## Reflection
[**Model Card**](model_card.md)

- I love recommender systems, and am glad I can "show what I know": in-class concepts actually being used outside of class!
- Garbage in, garbage out: your system is only limited by your data. In this case, my system suffers from a small dataset size (10 entries) which would be a stretch goal to add

## UML Class Diagram
```mermaid
classDiagram
    class Song {
        -song_id: int
        -id_num: int
        -title: str
        -artist: str
        -year: int
        -genre: str
        -mood: str
        -energy: float
        -tempo_bpm: int
        -valence: float
        -danceability: float
        -acousticness: float
        -vector: ndarray
        +to_dict() dict
        +to_display_dict() dict
    }

    class Description {
        -description_id: int
        -name: str
        -type: str
        -description: str
        +to_dict() dict
    }

    class UserProfile {
        -user_id: int
        -name: str
        -history: deque[int]
        -favorite_genre: str
        -favorite_mood: str
        -target_energy: float
        -likes_acoustic: bool
        -debug: bool
        +__init__(user_id, name, favorite_genre, favorite_mood, target_energy, likes_acoustic, debug)
        +add_to_history(song_name: str, song_id: int)
    }

    class SongLibrary {
        -songs: dict[int, Song]
        -genres: list[str]
        -moods: list[str]
        -genre_descriptions: dict[str, Description]
        -mood_descriptions: dict[str, Description]
        -song_df: DataFrame
        -avg_vector: ndarray
        -feature_index: dict[str, int]
        -debug: bool
        +__init__(songs_csv_filename: str, descriptions_csv_filename: str, debug: bool, use_cache: bool)
        -_load_songs(songs_csv_path: str, use_cache: bool)
        -_load_descriptions(descriptions_csv_path: str, use_cache: bool)
        -_get_cache_path(original_filename: str) Path
        -_is_cache_valid(original_path: Path, cache_path: Path) bool
        +get_description_for_genre(name: str) Description
        +get_description_for_mood(name: str) Description
    }

    class Recommender {
        -library: SongLibrary
        -weights: ndarray
        -weights_dict: dict
        -debug: bool
        +__init__(lib: SongLibrary, weights: dict, debug: bool)
        -_build_weights_vector(lib: SongLibrary) ndarray
        +similarity(song_a: Song, song_b: Song) float
        +top_k_similar(song_a: Song, k: int) list[Song]
        +top_k_similar_list(song_a: Song, song_list: list[Song], k: int) list[tuple[Song, float]]
        +top_k_similar_vec(song_vec: ndarray, k: int, user_profile: UserProfile) list[Song]
        +recommend(user_profile: UserProfile, k: int) list[Song]
        -_avg_history_vec(user_profile: UserProfile) ndarray
        +explain_recommendation(user_profile: UserProfile, song: Song) str
        +explain_recommendation_2(user_profile: UserProfile, song: Song) str
        +explain_recommendation_ai(user_profile: UserProfile, song: Song) str
        -_call_gemini(contents: str, metadata: bool) tuple[bool, str, str, str]
        -_desc_percent(p: float) str
        -_describe_tempo(t: float) str
        -_arrange_prompt(...) str
    }

    class System {
        -library: SongLibrary
        -users: dict[int, UserProfile]
        -recommender: Recommender
        -next_user_id: int
        -debug: bool
        +__init__(songs_csv_filename: str, descriptions_csv_filename: str, debug: bool, use_cache: bool)
        +add_user(name: str, favorite_genre: str, favorite_mood: str, target_energy: float|str, likes_acoustic: bool) UserProfile
        +get_recommendations(user_id: int, k: int) list[Song]
        +display_song(song_id: int) dict
        +format_str_vector(vector: ndarray) str
    }

    %% Composition (strong ownership, whole responsible for part lifecycle)
    System "1" *-- "1" SongLibrary : owns
    System "1" *-- "1" Recommender : owns
    SongLibrary "1" *-- "1..*" Song : creates & owns
    SongLibrary "1" *-- "0..*" Description : owns
    Recommender "1" -- "1" SongLibrary : references

    %% Aggregation (weak ownership, part can exist independently)
    System "1" o-- "1..*" UserProfile : manages

    %% Association (via song history)
    UserProfile "1" --> "0..*" Song : references via history
```