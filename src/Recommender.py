from typing import List,Optional
import os
from google import genai
import numpy as np
from SongLibrary import SongLibrary, Song, Description
from UserProfile import UserProfile

ROLE = "<role>You are a music recommendation assistant. Your job is to explain, in a warm, conversational tone, why a specific song was recommended the user.</role>"

RULES = """<constraints>
- Use only the data provided below — no outside facts about the artist, song, lyrics, charts, or biography.
- Write 2-3 flowing sentences, no bullets or headers. Pick the 2-3 strongest reasons, don't list everything.
- You may name at most one similar song, only if it strengthens the explanation.
- Write in second person, addressing the user directly. Never use first person (e.g. I think). The explanation describes the match, not your reasoning process.
</constraints>

<mood_bridging>
Compare the recommended song's mood to the user history song's mood:
1. SAME DIRECTION (both positive/high-energy, just different labels, e.g. "Upbeat" vs. "Empowered") → connect additively ("X features... and Y shares that same..."). Never use "even though" or "despite" here.
2. OPPOSING (different energy/valence) → find a shared musical element (tempo, rhythm, instrumentation, dynamics) and use it as a bridge: acknowledge the mood difference, then pivot to what still connects them.
3. OPPOSING with no shared element → state the mood difference honestly, don't force a connection.
</mood_bridging>
"""

EXAMPLE = """<example>
<song_data>
<recommended_song> Rolling in the Deep by Adele, Pop genre, Empowered mood, high energy, mid tempo [Mood Description] Empowered: Bold, driving rhythms with soaring melodies, strong bass, and anthemic builds that make you feel unstoppable. [Genre Description] Pop: Bright, polished production with catchy melodies, simple structures, and hooks that stick in your head instantly.</recommended_song>
<most_similar_history_song> Uptown Funk by Mark Ronson feat. Bruno Mars, Pop genre, Upbeat mood, high energy, mid tempo. [Mood Description] Upbeat: Fast tempos, bright major-key melodies, punchy beats, and an overall high-energy, feel-good bounce.. [Genre Description] Pop: Bright, polished production with catchy melodies, simple structures, and hooks that stick in your head instantly.</most_similar_history_song>
<deterministic_match_data>
Matches user favorites: genre, Low acousticness
Matches user history: energy, tempo, danceability</deterministic_match_data>
</song_data>
</example>
""" 

class Recommender:
    """
    Computes song similarity and generates recommendations using weighted vectors.

    Attributes:
        weights: Weight vector for feature importance (numpy array) matches dimensions of Song vector
        weights_dict: Dictionary of non-1.0 weights, hardcoded for key features
    """

    DEFAULT_WEIGHTS = {
        "genre": 2,
        "mood": 0.7,  # diversity penalty: encourage exloration
        "energy": 1.2,
        # "artist": 0.5,
    }

    def __init__(
        self,
        lib: SongLibrary,
        weights: dict = DEFAULT_WEIGHTS,
        debug = False,
    ):
        """Initialize recommender with weights vector (populated from weights_dict)."""
        self.weights_dict = weights
        self.weights = self._build_weights_vector(lib)
        self.library = lib
        self.debug = debug

    def _build_weights_vector(self, lib: SongLibrary) -> np.ndarray:
        """
        Build weights vector from weights_dict, defaulting to 1.0 for unspecified features.
        Skips features not present in the song vector (e.g., 'artist').

        Args:
            lib: SongLibrary instance with genres and moods

        Returns:
            Numpy array of weights matching song vector dimensions
        """
        # Calculate vector dimensions
        num_genres = len(lib.genres)
        num_moods = len(lib.moods)
        num_numeric_features = (
            6  # year, tempo_bpm, energy, valence, danceability, acousticness
        )
        vector_length = num_genres + num_moods + num_numeric_features

        # Start with all 1s (default weight)
        weights = np.ones(vector_length)

        # Map feature names to their index ranges in the vector
        idx = 0
        feature_indices = {}

        # Genre one-hot encoding
        feature_indices["genre"] = (idx, idx + num_genres)
        idx += num_genres

        # Mood one-hot encoding
        feature_indices["mood"] = (idx, idx + num_moods)
        idx += num_moods

        # Numeric features (each gets 1 index)
        numeric_features = [
            "year",
            "tempo_bpm",
            "energy",
            "valence",
            "danceability",
            "acousticness",
        ]
        for feat in numeric_features:
            feature_indices[feat] = (idx, idx + 1)
            idx += 1

        # Apply custom weights from weights_dict, skipping invalid features
        for feature_name, weight in self.weights_dict.items():
            if feature_name not in feature_indices:
                # Skip features not in the song vector (e.g., 'artist')
                continue
            start, end = feature_indices[feature_name]
            weights[start:end] = weight

        return weights

    def similarity(self, song_a: Song, song_b: Song) -> float:
        """
        Computes similarity score between two songs using weighted vectors.

        Args:
            song_a: First Song object
            song_b: Second Song object

        Returns:
            Similarity score (float, typically 0-1)
        """
        # Logic is implemented to penalize repetition (e.g., an "artist penalty") or reward variety to prevent "filter bubbles."
        # 	The feature is documented in the Model Card explaining how it improves fairness.

        a = song_a.vector
        b = song_b.vector
        if not a or b:
            print("Error: song vectors not found")
            return 0

        a = a * self.weights
        b = b * self.weights

        return np.dot(a, b)

    def top_k_similar_list(
        self, song_a: Song, song_list: List[Song], k: int = 3
    ) -> List[tuple[Song, float]]:
        """
        Returns the k most similar songs to song_a from a provided list of songs.
        WARNING! similarity scores are arbitrary - this is a bug. TODO (vectors unnormalized somehwere?)

        Args:
            song_a: Reference Song object
            song_list: List of Song objects to search from
            k: Number of similar songs to return

        Returns:
            List of tuples (Song, similarity_score) sorted by descending similarity
        """
        weighted_a = song_a.vector * self.weights

        # Extract vectors from Song objects into a numpy array
        vectors = np.array([song.vector for song in song_list])

        # Vectorized computation
        weighted_vectors = vectors * self.weights
        similarities = weighted_vectors @ weighted_a

        # Get top k and map back to Song objects with scores
        k = min(k, len(song_list))  # Ensure k doesn't exceed list size
        top_indices = np.argsort(similarities)[-k:][::-1]

        return [(song_list[i], float(similarities[i])) for i in top_indices]

    def top_k_similar(self, song_a: Song, k: int) -> List[Song]:
        """
        Returns the k most similar songs to song_a from the library.

        Args:
            song_a: Reference Song object
            k: Number of similar songs to return

        Returns:
            List of k Song objects, sorted by descending similarity
        """
        weighted_a = song_a.vector * self.weights

        # Extract vectors from Song objects into a numpy array
        song_ids = list(self.library.songs.keys())
        vectors = np.array([self.library.songs[sid].vector for sid in song_ids])

        # Vectorized computation
        weighted_vectors = vectors * self.weights
        similarities = weighted_vectors @ weighted_a

        # Get top k and map back to Song objects
        top_indices = np.argsort(similarities)[-k:][::-1]

        return [self.library.songs[song_ids[i]] for i in top_indices]

    def top_k_similar_vec(
        self, song_vec: np.ndarray, k: int, user_profile: Optional[UserProfile] = None
    ) -> List[Song]:
        """
        Returns the k most similar songs to song_vec from the library.
        Optionally filters out songs in user's history and swaps in best-scored history songs if needed.

        Args:
            song_vec: vector representing a song
            k: Number of similar songs to return
            user_profile: Optional UserProfile to exclude history songs from recommendations

        Returns:
            List of up to k Song objects, sorted by descending similarity.
            If user_profile provided: excludes history songs, and swaps back best-scored history songs if fewer than k remain.
        """
        weighted_a = song_vec * self.weights

        # Extract vectors from Song objects into a numpy array
        song_ids = list(self.library.songs.keys())
        vectors = np.array([self.library.songs[sid].vector for sid in song_ids])

        # Vectorized computation to get scores
        weighted_vectors = vectors * self.weights
        similarities = weighted_vectors @ weighted_a

        # Fetch more candidates if filtering history, to maintain k results
        fetch_k = k * 2 if user_profile else k
        fetch_k = min(fetch_k, len(song_ids))
        top_indices = np.argsort(similarities)[-fetch_k:][::-1]

        if user_profile:
            user_history_ids = set(user_profile.history)
            result = []
            fallback = []  # Songs from history for rotation/swap if needed

            # Iterate through top candidates in score order
            for idx in top_indices:
                song = self.library.songs[song_ids[idx]]
                if song.id_num not in user_history_ids:
                    result.append(song)
                else:
                    fallback.append(song)

                if len(result) >= k:
                    break

            # Rotation: swap in best-scored history songs if we have fewer than k
            if len(result) < k and fallback:
                result.extend(fallback[: k - len(result)])

            return result
        else:
            return [self.library.songs[song_ids[i]] for i in top_indices[:k]]

    def recommend(self, user_profile: UserProfile, k: int = 5) -> List[Song]:
        """
        Generates recommendations by averaging vectors from user's history.
        Uses _avg_history_vec to find average, then finds k most similar songs.
        Filters out songs already in user's history to avoid recommending listened songs.

        Args:
            user_profile: UserProfile instance with listening history
            k: Number of recommendations to return

        Returns:
            List of k recommended Song objects
        """
        # calc avg
        avg_vec = self._avg_history_vec(user_profile)
        # get top similar to avg, excluding user history
        return self.top_k_similar_vec(avg_vec, k, user_profile)

    def _avg_history_vec(self, user_profile: UserProfile) -> np.ndarray:
        """
        Computes average vector across all songs in user's history.

        Args:
            user_profile: UserProfile with history of song_ids

        Returns:
            Average feature vector (numpy array)
        """
        if not user_profile.history:
            # user has no history, modify the average vector
            first_vec = self.library.avg_vector.copy()

            num_genres = len(self.library.genres)

            # bias towards user favorites, if set
            if user_profile.favorite_genre in self.library.genres:
                genre_idx = self.library.genres.index(user_profile.favorite_genre)
                first_vec[genre_idx] = 1.0

            if user_profile.favorite_mood in self.library.moods:
                mood_idx = num_genres + self.library.moods.index(
                    user_profile.favorite_mood
                )
                first_vec[mood_idx] = 1.0

            energy_idx = self.library.feature_index["energy"]
            first_vec[energy_idx] = user_profile.target_energy

            acousticness_idx = self.library.feature_index["acousticness"]
            first_vec[acousticness_idx] = 1.0 if user_profile.likes_acoustic else 0.0

            return first_vec

        vectors = []
        weights = []

        for rank, song_id in enumerate(user_profile.history):
            weight = 1 / (rank + 1)
            song = self.library.songs[int(song_id)]
            vectors.append(song.vector)
            weights.append(weight)

        vectors = np.array(vectors)
        weights = np.array(weights)

        return np.average(vectors, axis=0, weights=weights)

    def explain_recommendation_2(self, user_profile: UserProfile, song: Song) -> str:
        """
        Generates a human-readable explanation for why a song was recommended.
        2nd version for AI prompting

        Checks genre, mood, and numeric features (energy, tempo, valence, danceability,
        acousticness) against user preferences and listening history. Returns a list
        of explanations reflecting the actual scoring function used in similarity.

        Args:
            user_profile: UserProfile with favorite preferences and listening history
            song: Song object to explain

        Returns:
            Multi-line string with one explanation per line
        """

        SIM_THRESH = 0.25
        avg_vec = self._avg_history_vec(user_profile)
        # determining correct output "based on your history"
        has_history = bool(len(user_profile.history) > 0)

        if len(avg_vec) != len(song.vector):
            return "Error: dimension mismatch. Could not provide explanation"

        # expl = []
        fav_match = []
        history_match = []

        if song.genre == user_profile.favorite_genre:
            fav_match.append("genre")
        elif has_history:
            genre_idx = self.library.feature_index[song.genre]
            if avg_vec[genre_idx] > 0.5:
                history_match.append(f"genre")

        if song.mood == user_profile.favorite_mood:
            fav_match.append(f"mood")
        elif has_history:
            mood_idx = self.library.feature_index[song.mood]
            if avg_vec[mood_idx] > 0.5:
                history_match.append(f"mood")

        if has_history:
            energy_idx = self.library.feature_index["energy"]
            if abs(song.vector[energy_idx] - avg_vec[energy_idx]) < SIM_THRESH:
                history_match.append("energy")

            tempo_idx = self.library.feature_index["tempo_bpm"]
            if abs(song.vector[tempo_idx] - avg_vec[tempo_idx]) < SIM_THRESH:
                history_match.append("tempo")

            valence_idx = self.library.feature_index["valence"]
            if abs(song.vector[valence_idx] - avg_vec[valence_idx]) < SIM_THRESH:
                history_match.append("valence")

            danceability_idx = self.library.feature_index["danceability"]
            if (
                abs(song.vector[danceability_idx] - avg_vec[danceability_idx])
                < SIM_THRESH
            ):
                history_match.append("danceability")

        acousticness_idx = self.library.feature_index["acousticness"]
        if user_profile.likes_acoustic and song.vector[acousticness_idx] > 0.7:
            fav_match.append("High acousticness")
        elif not user_profile.likes_acoustic and song.vector[acousticness_idx] < 0.3:
            fav_match.append("Low acousticness")
        elif has_history and (
            abs(song.vector[acousticness_idx] - avg_vec[acousticness_idx]) < SIM_THRESH
        ):
            history_match.append("Acousticness")

        if not fav_match and not history_match:
            return "Recommended based on song's popularity in the song library. Listen to more songs to get better recommendations!"
            # closest cosim distance to the most average song vector

        fav = ""
        if fav_match:
            fav = "Matches user favorites: " + ", ".join(fav_match)
        hist = ""
        if history_match:
            hist = "Matches user history: " + ", ".join(history_match)

        return "\n".join([fav, hist])


    def explain_recommendation(self, user_profile: UserProfile, song: Song) -> str:
        """
        Generates a human-readable explanation for why a song was recommended.

        Checks genre, mood, and numeric features (energy, tempo, valence, danceability,
        acousticness) against user preferences and listening history. Returns a list
        of explanations reflecting the actual scoring function used in similarity.

        Args:
            user_profile: UserProfile with favorite preferences and listening history
            song: Song object to explain

        Returns:
            Multi-line string with one explanation per line
        """

        SIM_THRESH = 0.25
        avg_vec = self._avg_history_vec(user_profile)
        # determining correct output "based on your history"
        has_history = bool(len(user_profile.history) > 0)

        if len(avg_vec) != len(song.vector):
            return "Error: dimension mismatch. Could not provide explanation"

        expl = []
        if song.genre == user_profile.favorite_genre:
            expl.append(f"Matches your favorite genre: {user_profile.favorite_genre}")
        elif has_history:
            genre_idx = self.library.feature_index[song.genre]
            if avg_vec[genre_idx] > 0.5:
                expl.append(f"Genre matches your listening history: {song.genre}")

        if song.mood == user_profile.favorite_mood:
            expl.append(f"Matches your favorite mood: {user_profile.favorite_mood}")
        elif has_history:
            mood_idx = self.library.feature_index[song.mood]
            if avg_vec[mood_idx] > 0.5:
                expl.append(f"Mood matches your listening history: {song.mood}")

        if has_history:
            energy_idx = self.library.feature_index["energy"]
            if abs(song.vector[energy_idx] - avg_vec[energy_idx]) < SIM_THRESH:
                expl.append("Energy level matches your history")

            tempo_idx = self.library.feature_index["tempo_bpm"]
            if abs(song.vector[tempo_idx] - avg_vec[tempo_idx]) < SIM_THRESH:
                expl.append("Tempo matches your history")

            valence_idx = self.library.feature_index["valence"]
            if abs(song.vector[valence_idx] - avg_vec[valence_idx]) < SIM_THRESH:
                expl.append("Valence matches your history")

            danceability_idx = self.library.feature_index["danceability"]
            if (
                abs(song.vector[danceability_idx] - avg_vec[danceability_idx])
                < SIM_THRESH
            ):
                expl.append("Danceability matches your history")

        acousticness_idx = self.library.feature_index["acousticness"]
        if user_profile.likes_acoustic and song.vector[acousticness_idx] > 0.7:
            expl.append("High acousticness matches your preference")
        elif not user_profile.likes_acoustic and song.vector[acousticness_idx] < 0.3:
            expl.append("Low acousticness matches your preference")
        elif has_history and (
            abs(song.vector[acousticness_idx] - avg_vec[acousticness_idx]) < SIM_THRESH
        ):
            expl.append("Acousticness matches your history")

        if not expl:
            expl.append(
                "Recommended based on song's popularity in the song library. Listen to more songs to get better recommendations!"
            )
            # closest cosim distance to the most average song vector

        return "  " + "\n  ".join(expl)

    def _call_gemini(self, contents: str, metadata=False) -> tuple[bool, str, str, str]:
        """
        Call Google Gemini API with the given contents.

        Args:
            contents: Prompt text to send to Gemini
            metadata: If True, include token usage and response metadata in return value

        Returns:
            Tuple of (success, message, metadata_str) where:
            - success (bool): True if API call succeeded, False otherwise
            - message_text (str): Response text on success
            - err_msg (str): error message on failure
            - metadata_str (str): Formatted metadata string if metadata=True, empty string otherwise
        """
        if self.debug:
            print('attempting to call ai')
        try:
            model = os.getenv("GEMINI_MODEL")
            if not model:
                raise ValueError(
                    "Error connecting to AI - model not found in .env file"
                )
            api_key = os.getenv("GEMINI_API_KEY")
            if not api_key:
                raise ValueError(
                    "Error connecting to AI - api_key not found in .env file"
                )
            client = genai.Client(api_key=api_key)

            response = client.models.generate_content(model=model, contents=contents)

            if not response or not response.text:
                if self.debug:
                    print('Error: response or text is none', response)
                raise ValueError("Empty response")

            metadata_str = ""
            if metadata:
                metadata_lines = []
                usage = response.usage_metadata
                if usage:
                    metadata_lines.append(f"Prompt tokens: {usage.prompt_token_count}")
                    metadata_lines.append(
                        f"Response tokens: {usage.candidates_token_count}"
                    )
                    metadata_lines.append(f"Total tokens: {usage.total_token_count}")
                    metadata_lines.append(
                        f"Cached tokens: {usage.cached_content_token_count}"
                    )
                    metadata_lines.append(
                        f"Thoughts tokens: {usage.thoughts_token_count}"
                    )

                metadata_lines.append(f"Model version: {response.model_version}")
                metadata_lines.append(f"Response ID: {response.response_id}")

                if response.candidates:
                    for idx, candidate in enumerate(response.candidates):
                        metadata_lines.append(
                            f"Candidate {idx} - Finish reason: {candidate.finish_reason}"
                        )
                        metadata_lines.append(
                            f"Candidate {idx} - Safety ratings: {candidate.safety_ratings}"
                        )
                        metadata_lines.append(
                            f"Candidate {idx} - Avg logprobs: {candidate.avg_logprobs}"
                        )

                metadata_lines.append(f"Prompt feedback: {response.prompt_feedback}")
                metadata_lines.append(f"Function calls: {response.function_calls}")

                metadata_str = "\n".join(metadata_lines)

            return (True, str(response.text), "", metadata_str)
        except ValueError as e:
            if self.debug:
                print("_call_gemini ERROR!", e)
            return (False, "", str(e), "")

    @staticmethod
    def _desc_percent(p: float) -> str:
        """
        Convert a percentage value to a descriptive label (high, moderate, low).

        Args:
            p: Float value between 0 and 1 representing a percentage

        Returns:
            String label: "high" if p >= 0.7, "moderate" if p >= 0.3, else "low"
        """
        # 1 - 0.7 - 0.3 - 0 (30-40-30 split)
        return "high" if p >= 0.7 else "moderate" if p >= 0.3 else "low"
    @staticmethod
    def _describe_tempo(t: float) -> str:
        """
        Convert a tempo value (BPM) to a descriptive label (fast, mid, slow).

        Args:
            t: Tempo in beats per minute (BPM)

        Returns:
            String label: "fast" if t >= 120, "mid" if t >= 90, else "slow"
        """
        return "fast" if t >= 120 else "mid" if t >= 90 else "slow"

    def _arrange_prompt(
        self,
        user_profile: UserProfile,
        song: Song,
        desc: str,
        similar_songs: List[tuple[Song, float]],
        genre_descriptions: list[Description],
        mood_descriptions: dict[str, Description],
    ) -> str:
        """
        Arrange prompt components for the AI explanation generator.

        Constructs a structured prompt with song attributes, descriptions, and matching
        criteria to be sent to the Gemini API. Includes role definition, rules, examples,
        and song metadata (recommended song, most similar history song, match criteria).

        Args:
            user_profile: UserProfile with user preferences
            song: Song object being recommended
            desc: Deterministic matching criteria description (from explain_recommendation_2)
            similar_songs: List of (Song, similarity_score) tuples from user history
            genre_descriptions: List of Description objects for song genres
            mood_descriptions: Dictionary mapping mood names to Description objects

        Returns:
            Formatted prompt string ready for Gemini API call
        """

        def one_line_attribute(song: Song) -> str:
            return f"{song.title} by {song.artist}, {song.genre} genre, {song.mood} mood, {self._desc_percent(song.energy)} energy, {self._describe_tempo(song.tempo_bpm)} tempo"
        
        def one_line_desc(desc: Description) -> str:
            return f"{desc.name}: {desc.description}"

        role = ROLE
        rules = RULES
        example = EXAMPLE

        song_info = "".join(
            [
                "<recommended_song> ",
                one_line_attribute(song),
                " [Mood Description] ",
                one_line_desc(mood_descriptions[song.mood]),
                " [Genre Description] ",
                one_line_desc(genre_descriptions[song.genre]),
                "</recommended_song>"
            ]
        )

        sim_song, _ = similar_songs[0]
        sim_song_info = "".join(
            [
                "<most_similar_history_song> ",
                one_line_attribute(sim_song),
                ". [Mood Description] ",
                one_line_desc(mood_descriptions[sim_song.mood]),
                ". [Genre Description] ",
                one_line_desc(genre_descriptions[song.genre]),
                "</most_similar_history_song>"
            ]
        )

        match_data = "<deterministic_match_data>\n" + desc + "</deterministic_match_data>"

        # arrange
        parts = [role, rules, example, "<song_data>", song_info, sim_song_info, match_data, "</song_data>"]
        arranged = "\n".join(parts)

        return arranged

    def explain_recommendation_ai(self, user_profile: UserProfile, song: Song) -> str:
        """
        Generate an AI-powered explanation for a song recommendation.

        Uses Gemini API to create a conversational explanation combining deterministic
        matching criteria with song attributes, user history, and genre/mood descriptions.
        Falls back to a simple explanation if cold-start (fewer than 3 history items) or
        if the AI call fails.

        Args:
            user_profile: UserProfile with listening history and preferences
            song: Song object being recommended

        Returns:
            Human-readable explanation string from Gemini API, or fallback explanation
        """
        explanation = ""
        ai_success = False
        cold_start = bool(len(user_profile.history) < 3)
        # print(cold_start, len(user_profile.history), list(user_profile.history))
        if not cold_start:
            # convert user song ids to actual song objects
            user_history = [self.library.songs[song] for song in user_profile.history]
            # get simlar songs
            similar_songs = self.top_k_similar_list(song, user_history)

            # get genre descriptions
            genres: set[str] = set({song.genre})
            genres.update([s.genre for s, _ in similar_songs])
            genre_descriptions: dict[str, Description] = {}
            for g in genres:
                genre_descriptions[g] = self.library.get_description_for_genre(g)

            # get mood descriptions
            moods: set[str] = set({song.mood})
            moods.update([m.mood for m, _ in similar_songs])
            mood_descriptions: dict[str, Description] = {}
            for m in moods:
                mood_descriptions[m] = self.library.get_description_for_mood(m)

            # get dterministic description
            desc = self.explain_recommendation_2(user_profile, song)

            contents = self._arrange_prompt(
                user_profile,
                song,
                desc,
                similar_songs,
                genre_descriptions,
                mood_descriptions,
            )

            # call AI
            ai_success, response_text, err_msg, metadata = self._call_gemini(contents, metadata=True)
            explanation = response_text
            if self.debug:
                print('success=', ai_success, 'contents prompt=', contents, 'metadata=', metadata)
                print()

        # fallback case
        if not explanation:
            # first try to explain using favorite categoricals
            user_favs = []
            if song.genre == user_profile.favorite_genre:
                user_favs.append("genre")
            if song.mood == user_profile.favorite_mood:
                user_favs.append("mood")
            # then try to explain using accousticness and energy
            if not user_favs:
                if song.mood == user_profile.target_energy:
                    u_energy = self._desc_percent(user_profile.target_energy)
                    s_energy = self._desc_percent(song.energy)
                    if u_energy == s_energy:
                        user_favs.append(f"{u_energy} energy")

                if user_profile.likes_acoustic == (song.acousticness >= 0.5):
                    user_favs.append("acousticness")

            user_favs = "and ".join(user_favs)

            if user_favs:
                explanation = f"{song.title} is a popular song, and has your favorite {user_favs}."
            else:
                explanation = f"{song.title} is a popular song. Please listen to more songs first to get personalized explanations."
        if not cold_start and not ai_success:
            # tried ai but failed
            explanation += f" (Error generating AI explanation: {err_msg})"
        return explanation

