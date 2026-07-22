how to run pytest with verbose flag
python -m pytest -v

how to run streamlit app
python -m streamlit run app.py


# stretch


Diversity, Novelty, or Fairness Component


extra abt my implementation
the need for numpy and scikit
numpy supports matrices and fast vectorized computataions, scalable to large datasets
scikit has one hot encoding tools, ez. scalable to add an ml statistical model later on if we wish




- **genre** — the musical style or category a song belongs to (e.g., pop, jazz, hip-hop), often based on instrumentation, structure, and cultural convention.
- **mood** — the overall emotional tone or atmosphere a song evokes (e.g., chill, aggressive, romantic).
- **energy** — a measure of intensity and activity in a track, with high energy feeling fast, loud, and powerful, and low energy feeling calm or mellow.
- **tempo_bpm** — the speed of the song measured in beats per minute (BPM), indicating how fast or slow it feels rhythmically.
- **valence** — a measure of the musical positivity conveyed by a track, where high valence sounds happy/upbeat and low valence sounds sad/dark.
- **danceability** — how suitable a track is for dancing, based on factors like rhythm stability, beat strength, and tempo regularity.
- **acousticness** — a measure of how likely a track is to be acoustic (using natural, non-electronic instruments) versus electronically produced.


so my strategy is content-based filtering because there is no cold start problem, esp because there is such a tiny dataset.

whoohoo cosine similarity for the win! convert data into vectors of numbers.


use [energy, tempo_bpm (normalized), valence, danceability, acousticness] tempo should be normalized because it has a very large range compared to others
Moderate value — categorical features: genre and mood -> use OHE



## Cosine similarity

example you have two vectors genre, artist ,etc (must make pairwise sim vecs between one song and all other songs, then calc results and save the results persistently)

more storage required, need a datafile.

if i want to weight a category, i need to multiply all the oclumns by a weight (or technically sqrt(weight) bc cosim squares) before multiplying/sim



plain-text structural outline of the classes, their members, and how they relate.

---

**Song**
- Fields: `song_id`, `title`, `artist`, `genre`, `mood`, `energy`, `tempo_bpm`, `valence`, `danceability`, `acousticness`, `vector` (computed), `id_num` (matches song library)
- Methods: `to_display_dict()`
- Role: pure data holder, no similarity logic

---

**UserProfile**
- Fields: `user_id`, `name`, `history` (list of song_ids)
- Methods: `add_to_history(song_id)`
- Role: tracks identity + listening behavior only, no similarity logic, no direct Song references (decoupled via ids)
- history is a list of up to 10 songs, no duplicates

---

**SongLibrary**
- Fields: `songs` (dict of id_num to Song object)
- Methods: `_load(csv_path)` (internal — parses CSV → DataFrame → normalize + OHE → builds Song objects), `feature_matrix()`
- Role: owns loading/parsing/vector-building; the only place global normalization/OHE stats are computed

---

**Recommender**
- Fields: `weights` (weight vector), `weights_dict` (dict of non-1 weights, hardcoded)
- Methods: `similarity(song_a, song_b)`, `top_k_similar(song_a, k, library)`, `recommend_for_user(user_profile, k, library)` (aggregates similarity across user's history), `_avg_history_vec(user_profile)`
- Role: owns all similarity computation and recommendation logic; nothing else touches vectors directly. relies on song library to initialize its weights vector using weights_dict

---

**System**
- Fields: `library` (SongLibrary), `users` (dict of UserProfile), `recommender` (Recommender)
- Methods: `_load_from_csv(path)`, `get_recommendations(user_id, k)`, `display_song(song_id)`
- Role: orchestrator — wires repository, users, and recommender together; the only class that coordinates cross-object interactions

---

**Relationships**
- `System` *has-a* `SongLibrary`, *has-many* `UserProfile`, *has-a* `Recommender`
- `SongLibrary` *creates and owns* `Song` objects
- `Recommender` *depends on* `SongLibrary`
- `UserProfile` *references* `Song` indirectly via `song_id`
- `System.get_recommendations()` ties `UserProfile.history` + `Recommender` together to produce results, then optionally calls `Song.to_display_dict()` for UI output

