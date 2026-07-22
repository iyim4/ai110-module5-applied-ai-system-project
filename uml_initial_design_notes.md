plain-text structural outline of the classes, their members, and how they relate.

---

**Song**
- Fields: `song_id`, `title`, `artist`, `genre`, `mood`, `energy`, `tempo_bpm`, `valence`, `danceability`, `acousticness`, `vector` (computed), `id_num` (matches song library)
- Methods: `to_display_dict()`
- Role: pure data holder, no similarity logic

---

**UserProfile**
- Fields: `user_id`, `name`, `history` (list of song_ids), `liked_songs` (set), `disliked_songs` (set)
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
- Methods: `similarity(song_a, song_b)`, `top_k_similar(song_a, k, library)`, `recommend_for_user(user_profile, k, library)` (aggregates similarity across user's history)
- Role: owns all similarity computation and recommendation logic; nothing else touches vectors directly. relies on song library to initialize its weights vector using weights_dict

---

**System**
- Fields: `library` (SongLibrary), `users` (dict of UserProfile), `recommender` (Recommender)
- Methods: `_load_from_csv(path)`, `get_recommendations(user_id, k)`, `display_song(song_id)`
- Role: orchestrator — wires repository, users, and recommender together; the only class that coordinates cross-object interactions

---

**Relationships**
- `System` *has-a* `SongLibrary`, *has-many* `UserProfile`, *has-a* `SimilarityEngine`
- `SongLibrary` *creates and owns* `Song` objects
- `SimilarityEngine` *depends on* `SongLibrary` (reads `feature_matrix()`, `id_to_index`) — does not own Songs itself
- `UserProfile` *references* `Song` only indirectly via `song_id` (loose coupling, no direct object references)
- `System.get_recommendations()` ties `UserProfile.history` + `SimilarityEngine` together to produce results, then optionally calls `Song.to_display_dict()` for UI output
