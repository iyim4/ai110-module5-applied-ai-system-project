from typing import List, Dict, Optional
from dataclasses import dataclass, asdict
from pathlib import Path
from collections import deque
import csv
import os
import pickle
from dotenv import load_dotenv
from google import genai

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler

MAX_USER_HISTORY_LEN = 10
load_dotenv()  # needed to access env variables

# pylint: disable=pointless-string-statement


@dataclass
class Song:
    """
    Pure data holder for a song and its audio features.

    Attributes:
        song_id: Unique int identifier for the song
        id_num: Integer index matching position in SongLibrary
        title: Song title
        artist: Artist name
        genre: Genre classification
        mood: Mood classification
        energy: Energy level (float, typically 0-1)
        tempo_bpm: Tempo in beats per minute (int)
        valence: Musical positivity (float, typically 0-1)
        danceability: How danceable the song is (float, typically 0-1)
        acousticness: Acoustic quality (float, typically 0-1)
        vector: Computed feature vector for similarity computation (numpy array)
    """

    song_id: int  # TODO they are ints. see if we can combine them. this field gets casted to str
    id_num: int  # this is int, value i need
    title: str
    artist: str
    year: int
    genre: str
    mood: str
    energy: float
    tempo_bpm: int
    valence: float
    danceability: float
    acousticness: float
    vector: np.ndarray

    def to_dict(self) -> Dict:
        """
        Converts song to a dictionary with field names as keys and values.

        Returns:
            Dict with all song fields and their values
        """
        return asdict(self)

    def to_display_dict(self) -> Dict:
        """
        Converts song to a display-friendly dictionary format.

        Returns:
            Dict with song metadata for UI presentation (excludes vector)
        """
        d = asdict(self)
        d.pop("vector")
        return d


@dataclass
class Description:
    """
    Pure data holder for a description of genre or mood.

    Attributes:
        description_id: Unique int identifier for the description
        name: Genre or Mood name
        type: "genre" or "mood"
        description: 1-sentence description (recommended <150 characters)
    """

    description_id: int
    name: str  # what it is
    type: str  # genre or mood
    description: str  # main body text

    def to_dict(self) -> Dict:
        """
        Converts description to a dictionary with field names as keys and values.

        Returns:
            Dict with all song fields and their values
        """
        return asdict(self)


@dataclass
class UserProfile:
    """
    Tracks user identity and listening history.

    Attributes:
        user_id: Unique string identifier for the user
        name: User's name
        history: List of up to 10 song_ids the user has listened to (no duplicates)
        favorite_genre: User's preferred genre
        favorite_mood: User's preferred mood
        target_energy: Desired energy level for recommendations
        likes_acoustic: Whether user prefers acoustic music
    """

    def __init__(
        self,
        user_id: int,
        name: str,
        favorite_genre: str,
        favorite_mood: str,
        target_energy: float = 0.5,
        likes_acoustic: bool = False,
        debug: bool = False,
    ) -> None:
        self.user_id = user_id
        self.name = name
        self.favorite_genre = favorite_genre
        self.favorite_mood = favorite_mood
        self.target_energy = target_energy
        self.likes_acoustic = likes_acoustic
        self.history = deque()
        self.debug = debug

    def add_to_history(self, song_name: str, song_id: int) -> None:
        """
        Adds a song to user's history (maintains max 10 songs, no duplicates).

        Args:
            song_id: The song_id to add to history
        """
        # remove existing if present
        try:
            self.history.remove(song_id)
        except ValueError:
            pass
        # remove extra items
        if len(self.history) >= MAX_USER_HISTORY_LEN:
            self.history.pop()
        # add new song
        self.history.appendleft(song_id)
        if self.debug:
            print(f"{self.name} just listened to {song_name}")


class SongLibrary:
    """
    Owns all songs, loads from CSV, and computes global feature normalization.

    Attributes:
        songs: Dictionary mapping id_num (int) to Song objects
        genres: list of str of available genre categories
        moods: list of str of available mood categories
        song_df: DataFrame containing the raw song data from CSV
        avg_vector: Average feature vector across all songs in library
    """

    DEFAULT_DESCRIPTION = "No description found."

    def __init__(
        self,
        songs_csv_filename: str,
        descriptions_csv_filename: str = "",
        debug: bool = False,
        use_cache: bool = True,
    ):
        """Initialize song library by filename (searches in ../data/)."""

        # init instance variables
        self.songs: Dict[int, Song] = {}  # might be obsolete if we have song_df
        # TODO combine genre_descriptions and genres: genres is redundant
        self.genres: list[str] = []
        self.genre_descriptions: Dict[str, Description] = {}
        self.moods: list[str] = []
        self.mood_descriptions: Dict[str, Description] = {}
        self.song_df: pd.DataFrame
        self.avg_vector: np.ndarray
        self.feature_index: Dict[str, int] = {}  # maps feature names to vector indices
        self.debug = debug

        # Locate the data folder relative to this file
        current_dir = Path(__file__).parent
        project_root = current_dir.parent
        data_dir = project_root / "data"

        songs_csv_path = data_dir / songs_csv_filename
        if not songs_csv_path.exists():
            raise FileNotFoundError(
                f"CSV file '{songs_csv_filename}' not found at {songs_csv_path}"
            )
        self._load_songs(str(songs_csv_path), use_cache=use_cache)

        if descriptions_csv_filename == "":
            if self.debug:
                print("skipping loading descriptions")
        else:
            descriptions_csv_path = data_dir / descriptions_csv_filename
            if not descriptions_csv_path.exists():
                raise FileNotFoundError(
                    f"CSV file '{descriptions_csv_filename}' not found at {descriptions_csv_path}"
                )
            self._load_descriptions(str(descriptions_csv_path), use_cache=use_cache)

    def _get_cache_path(self, original_filename: str) -> Path:
        """Get the cache path for a given input file."""
        current_dir = Path(__file__).parent
        project_root = current_dir.parent
        cache_dir = project_root / "_cache"
        cache_dir.mkdir(exist_ok=True)
        return cache_dir / f"{Path(original_filename).name}.pkl"

    def _is_cache_valid(self, original_path: Path, cache_path: Path) -> bool:
        """Check if cache exists and is newer than the original file."""
        if not cache_path.exists():
            return False
        return cache_path.stat().st_mtime > original_path.stat().st_mtime

    def _load_songs(self, songs_csv_path: str, use_cache: bool = True) -> None:
        """
        Loads songs from CSV file and builds Song objects with normalized vectors.
        Uses cache if available and valid. Internal method: parses CSV → DataFrame →
        normalizes features + one-hot encodes → computes vectors → creates Song objects.

        Args:
            songs_csv_path: Path to the CSV file containing song data
            use_cache: Whether to use cached data if available (default True)
        """
        original_path = Path(songs_csv_path)
        cache_path = self._get_cache_path(songs_csv_path)

        # Try loading from cache
        if use_cache and self._is_cache_valid(original_path, cache_path):
            try:
                with open(cache_path, "rb") as f:
                    cached_data = pickle.load(f)
                self.songs = cached_data["songs"]
                self.song_df = cached_data["song_df"]
                self.genres = cached_data["genres"]
                self.moods = cached_data["moods"]
                self.avg_vector = cached_data["avg_vector"]
                self.feature_index = cached_data["feature_index"]
                if self.debug:
                    print(f"Loaded songs from cache: {cache_path}")
                return
            except (pickle.PickleError, KeyError, IOError):
                if self.debug:
                    print(f"Cache load failed, reprocessing from CSV")

        # Read CSV into DataFrame
        df = pd.read_csv(songs_csv_path)

        # Validate CSV header
        expected_columns = [
            "id",
            "title",
            "artist",
            "year",
            "genre",
            "mood",
            "energy",
            "tempo_bpm",
            "valence",
            "danceability",
            "acousticness",
        ]
        if list(df.columns) != expected_columns:
            raise ValueError(
                f"CSV header mismatch. Expected {expected_columns}, got {list(df.columns)}"
            )

        # Store DataFrame for later reference
        self.song_df = df

        # Extract unique genres and moods for metadata
        self.genres = sorted(df["genre"].unique().tolist())
        self.moods = sorted(df["mood"].unique().tolist())

        # One-hot encode categorical variables (genre, mood)
        encoder = OneHotEncoder(sparse_output=False, categories="auto")
        categorical_encoded = encoder.fit_transform(df[["genre", "mood"]])

        # Normalize year, tempo_bpm to 0-1 range so it scales with other normalized features
        scaler = MinMaxScaler()
        year_tempo_normalized = scaler.fit_transform(df[["year", "tempo_bpm"]])

        # Build vector for each song and create Song objects
        for idx, row in df.iterrows():
            # Concatenate features in order: [one-hot genre], [one-hot mood],
            # normalized year, normalized tempo_bpm, energy, valence, danceability, acousticness
            vector = np.concatenate(
                [
                    categorical_encoded[idx],  # one-hot encoded genre + mood
                    year_tempo_normalized[idx],  # normalized year and tempo_bpm
                    [
                        row["energy"],
                        row["valence"],
                        row["danceability"],
                        row["acousticness"],
                    ],
                ]
            )

            song = Song(
                song_id=int(row["id"]),
                id_num=int(row["id"]),
                title=row["title"],
                artist=row["artist"],
                year=row["year"],
                genre=row["genre"],
                mood=row["mood"],
                energy=float(row["energy"]),
                tempo_bpm=int(
                    row["tempo_bpm"]
                ),  # NOT the same as the normalized tempo_bpm stored in df
                valence=float(row["valence"]),
                danceability=float(row["danceability"]),
                acousticness=float(row["acousticness"]),
                vector=vector,
            )
            # add to song dict
            self.songs[int(row["id"])] = song

        # create average vector
        vectors = np.array([song.vector for song in self.songs.values()])
        self.avg_vector = np.mean(vectors, axis=0)

        # create map of feature to index, for the song vectors
        self.feature_index = {}
        idx = 0

        for genre in self.genres:
            self.feature_index[genre] = idx
            idx += 1

        for mood in self.moods:
            self.feature_index[mood] = idx
            idx += 1

        self.feature_index["year"] = idx
        idx += 1
        self.feature_index["tempo_bpm"] = idx
        idx += 1
        self.feature_index["energy"] = idx
        idx += 1
        self.feature_index["valence"] = idx
        idx += 1
        self.feature_index["danceability"] = idx
        idx += 1
        self.feature_index["acousticness"] = idx

        # Save to cache
        if use_cache:
            try:
                cache_data = {
                    "songs": self.songs,
                    "song_df": self.song_df,
                    "genres": self.genres,
                    "moods": self.moods,
                    "avg_vector": self.avg_vector,
                    "feature_index": self.feature_index,
                }
                with open(cache_path, "wb") as f:
                    pickle.dump(cache_data, f)
                if self.debug:
                    print(f"Cached processed songs to: {cache_path}")
            except (pickle.PickleError, IOError):
                if self.debug:
                    print(f"Warning: Failed to save cache to {cache_path}")

        if self.debug:
            print(f"Successfully loaded {len(self.songs)} songs from {songs_csv_path}")

    def _load_descriptions(
        self, descriptions_csv_path: str, use_cache: bool = True
    ) -> None:
        """
        Loads descriptions from CSV file. Uses cache if available and valid.
        Internal method: parses CSV → populates the corresponding descriptions dictionary

        Args:
            descriptions_csv_path: Path to the CSV file containing description data
            use_cache: Whether to use cached data if available (default True)
        """
        original_path = Path(descriptions_csv_path)
        cache_path = self._get_cache_path(descriptions_csv_path)

        # Try loading from cache
        if use_cache and self._is_cache_valid(original_path, cache_path):
            try:
                with open(cache_path, "rb") as f:
                    cached_data = pickle.load(f)
                self.genre_descriptions = cached_data["genre_descriptions"]
                self.mood_descriptions = cached_data["mood_descriptions"]
                if self.debug:
                    print(f"Loaded descriptions from cache: {cache_path}")
                return
            except (pickle.PickleError, KeyError, IOError):
                if self.debug:
                    print(f"Cache load failed, reprocessing from CSV")

        with open(descriptions_csv_path, "r", encoding="utf-8") as f:
            reader = csv.reader(f)

            # Read and validate header
            try:
                header = next(reader)
            except StopIteration:
                print("Error: descriptions CSV file is empty")
                return

            if header != ["id", "type", "name", "description"]:
                print(
                    f"Error: CSV header mismatch. Expected ['id', 'type', 'name', 'description'], got {header}"
                )
                return

            # Process each line
            for line_num, row in enumerate(reader, start=2):
                if len(row) != 4:
                    print(
                        f"Error: Line {line_num} has invalid format. Expected 4 fields, got {len(row)}"
                    )
                    continue

                try:
                    description_id = int(row[0])
                    desc_type = row[1].strip()
                    name = row[2].strip()
                    description_text = row[3].strip()

                    desc = Description(
                        description_id=description_id,
                        name=name,
                        type=desc_type,
                        description=description_text,
                    )

                    if desc_type == "genre":
                        self.genre_descriptions[name] = desc
                    elif desc_type == "mood":
                        self.mood_descriptions[name] = desc
                    else:
                        print(
                            f"Error: Line {line_num} has invalid type '{desc_type}'. Must be 'genre' or 'mood'"
                        )

                except ValueError:
                    print(f"Error: Line {line_num} has invalid description_id")
                    continue
        if self.debug:
            print(
                f"Successfully loaded {len(self.mood_descriptions)} mood and {len(self.genre_descriptions)} genre descriptions from {descriptions_csv_path}"
            )

        # fill in null entries
        missing: List[str] = []
        unique_id = len(self.genre_descriptions)
        for g in self.genres:
            if g not in self.genre_descriptions:
                self.genre_descriptions[g] = Description(
                    unique_id, g, "genre", self.DEFAULT_DESCRIPTION
                )
                unique_id += 1
                missing.append(f"{g} (genre)")
        for m in self.moods:
            if m not in self.mood_descriptions:
                self.mood_descriptions[m] = Description(
                    unique_id, m, "mood", self.DEFAULT_DESCRIPTION
                )
                unique_id += 1
                missing.append(f"{m} (mood)")

        if self.debug:
            if missing:
                print(
                    f"  Warning! Missing description data (in songs but not descriptions):",
                    ", ".join(missing),
                )
            else:
                print("  No missing description data found")

        # Save to cache
        if use_cache:
            try:
                cache_data = {
                    "genre_descriptions": self.genre_descriptions,
                    "mood_descriptions": self.mood_descriptions,
                }
                with open(cache_path, "wb") as f:
                    pickle.dump(cache_data, f)
                if self.debug:
                    print(f"Cached processed descriptions to: {cache_path}")
            except (pickle.PickleError, IOError):
                if self.debug:
                    print(f"Warning: Failed to save cache to {cache_path}")

    def get_description_for_genre(self, name: str):
        if self.debug and (name not in self.genre_descriptions):
            print(
                "get_description_for_genre ERROR! genre ", name, "not in descriptions!"
            )
        return self.genre_descriptions.get(name, self.DEFAULT_DESCRIPTION)

    def get_description_for_mood(self, name: str):
        if self.debug and (name not in self.mood_descriptions):
            print(
                "get_description_for_genre ERROR! mood ", name, "not in descriptions!!"
            )
        return self.mood_descriptions.get(name, self.DEFAULT_DESCRIPTION)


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
    ):
        """Initialize recommender with weights vector (populated from weights_dict)."""
        self.weights_dict = weights
        self.weights = self._build_weights_vector(lib)
        self.library = lib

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

    def _call_gemini(self, contents: str, metadata=False) -> tuple[bool, str, str]:
        """
        Call Google Gemini API with the given contents.

        Args:
            contents: Prompt text to send to Gemini
            metadata: If True, include token usage and response metadata in return value

        Returns:
            Tuple of (success, message, metadata_str) where:
            - success (bool): True if API call succeeded, False otherwise
            - message (str): Response text on success, error message on failure
            - metadata_str (str): Formatted metadata string if metadata=True, empty string otherwise
        """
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

            if not response or response.text:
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

            return (True, str(response.text), metadata_str)
        except Exception as e:
            return (False, str(e), "")

    def _arrange_prompt(
        self,
        user_profile: UserProfile,
        song: Song,
        desc: str,
        similar_songs: List[tuple[Song, float]],
        genre_descriptions: list[Description],
        mood_descriptions: dict[str, Description],
    ) -> str:
        """arragnes parts

        changes: most similar song rather than songs
        """

        def one_line_attribute(song: Song) -> str:
            # 2. Translate numeric features into natural-language descriptors
            def desc_percent(p: float) -> str:
                # 1 - 0.7 - 0.3 - 0 (30-40-30 split)
                return "high" if p >= 0.7 else "moderate" if p >= 0.3 else "low"

            def describe_tempo(t: float) -> str:
                return "fast" if t >= 120 else "mid" if t >= 90 else "slow"

            return f"{song.title} by {song.artist}, {song.genre} genre, {song.mood} mood, {desc_percent(song.energy)} energy, {describe_tempo(song.tempo_bpm)} tempo"

        print("desc", mood_descriptions, genre_descriptions)

        def one_line_desc(desc: Description) -> str:
            return f"{desc.name}: {desc.description}"

        # def bucket_similarity(pct: float) -> str:
        #     if pct >= 8.0:
        #         return "very similar"
        #     elif pct >= 5.0:
        #         return "similar"
        #     else:
        #         return "somewhat similar"

        header = "You are a music recommendation assistant. Your job is to explain, in a warm, conversational tone, why a specific song was recommended the user."

        rules = """
Rules:
- Use ONLY the data provided below. Do not introduce outside facts about the artist, song, lyrics, chart history, or biography, even if you know them.
- Synthesize the match reasons and similar songs into 1-2 flowing sentences, not a checklist. Pick the 2-3 strongest reasons rather than listing all of them.
- If similar songs are provided, you may name at most one, only if it meaningfully strengthens the explanation.
- Output length: 2-3 sentences, no bullet points, no headers.

First, check whether the two moods are actually in tension:
- SAME DIRECTION (e.g. both positive/high-energy, just different labels like "Upbeat" and "Empowered"): connect them additively — "X features... and Y shares that same..." Do NOT say "even though" or "despite."
- OPPOSING (e.g. one low-energy/melancholic, one high-energy): use a concessive bridge — acknowledge the difference, then point to the shared musical element that still connects them.

Even when two songs have different moods, their mood descriptions often share underlying musical elements (e.g. tempo, rhythm style, instrumentation, dynamics). Before writing your explanation:
1. Identify any elements that appear in both mood descriptions
2. If you find a shared element, use it as a bridge in your explanation: acknowledge the mood is different, but point out the specific musical quality that still connects them.
3. If no elements are shared, do not force a connection — simply note the mood difference honestly.
        """

    

        example = """
Input data: Rolling in the Deep, Pop/Empowered, high-energy, mid-tempo; matches genre + energy + tempo to Uptown Funk

Ideal output:
Rolling in the Deep is a strong match because it's got the same high-energy, anthemic pop feel you tend to gravitate toward — the bold rhythm and driving energy are right in line with your favorites. It's also got a similar vibe to Uptown Funk, which you've enjoyed before.
        """  # bad example because input data is short for human readabale but bad for ai to pattern-match against

        # - Do not state raw numeric values (e.g. "energy 0.8", "tempo 105",
        #   "6.79% similar") to the user. Translate them into natural language
        #   (e.g. "high energy", "similar vibe to songs you've loved").

        # question = "[User Question]: Why was this song recommended to me?"

        song_info = "".join(
            [
                "[Recommended Song] ",
                one_line_attribute(song),
                " [Mood Description] ",
                one_line_desc(mood_descriptions[song.mood]),
                " [Genre Description] ",
                one_line_desc(genre_descriptions[song.genre]),
            ]
        )

        sim_song, _ = similar_songs[0]
        sim_song_info = "".join(
            [
                "[Most Similar Song From User History] ",
                one_line_attribute(sim_song),
                ". [Mood Description] ",
                one_line_desc(mood_descriptions[sim_song.mood]),
                ". [Genre Description] ",
                one_line_desc(genre_descriptions[song.genre]),
            ]
        )

        match_data = "[Deterministic Match Data]\n" + desc

        # similar_lst: list[str] = ["[Similar Songs in Your History]"]
        # for song, sim_score in similar_songs:
        #     similar_lst.append(
        #         one_line_attribute(song)
        #     )  # TODO fix sim scores f"{sim_score}% similar: " +
        # similar = "\n".join(similar_lst)

        # genre_lst = ["[Genre Context]"]
        # for g in genre_descriptions:
        #     genre_lst.append(one_line_desc(g))
        # genre = "\n".join(genre_lst)

        # mood_lst = ["[Mood Context]"]
        # for m in mood_descriptions:
        #     mood_lst.append(one_line_desc(m))
        # mood = "\n".join(mood_lst)

        # arrange
        parts = [header, rules, song_info, sim_song_info, match_data]
        arranged = "\n".join(parts)

        """
output from 7-26-26
**** contents to be sent to AI: *****
You are an assistant explaining why a song was recommended to user Poppy.

[User Question]: Why was Rolling in the Deep recommended to me?

[Info about this song] Rolling in the Deep by Adele, genre Pop, mood Empowered, energy 0.8, tempo 105 

[Deterministic Match Data]
Matches your favorite genre: Pop
Energy level matches your history
Tempo matches your history
Danceability matches your history
Low acousticness matches your preference

[Similar Songs in Your History]
6.790161245775721% similar: Uptown Funk by Mark Ronson feat. Bruno Mars, genre Pop, mood Upbeat, energy 0.9, tempo 115 
6.605250455932902% similar: Shape of You by Ed Sheeran, genre Pop, mood Playful, energy 0.7, tempo 96 
6.493159319159903% similar: Girls Like You by Maroon 5 feat. Cardi B, genre Pop, mood Romantic, energy 0.6, tempo 124 

[Genre Context]
Pop: Bright, polished production with catchy melodies, simple structures, and hooks that stick in your head instantly.

[Mood Context]
Playful: Light, bouncy rhythms with bright instrumentation, quirky melodic twists, and an energetic, carefree bounce.
Romantic: Warm, smooth melodies with tender vocals, soft dynamics, and lush harmonies that feel intimate and close.
Upbeat: Fast tempos, bright major-key melodies, punchy beats, and an overall high-energy, feel-good bounce.
Empowered: Bold, driving rhythms with soaring melodies, strong bass, and anthemic builds that make you feel unstoppable.
TESTING
        """

        return arranged

    def explain_recommendation_ai(self, user_profile: UserProfile, song: Song) -> str:
        # harness to get an ai explanation why a songs was recommended
        """
        connect:
        system - current song data/attributes

        song explanations via explain_recommendataion (the old version) bc it does have some comparisons
        top 3 similar songs from user history and their full attributes

        genre explanations via get_description_for_genre/mood for all songs mentionsed

        prompt header,

        send to llm

        return string explanation, print metadata if debug is true
        """
        explanation = ""
        ai_success = False
        cold_start = bool(len(user_profile.history) < 3)

        if not cold_start:
            # convert user song ids to actual song objects
            user_history = [self.library.songs[song] for song in user_profile.history]
            # get simlar songs
            similar_songs = self.top_k_similar_list(song, user_history)

            # get genre descriptions
            genres: set[str] = set({song.genre})
            genres.update([s.genre for s, _ in similar_songs])
            genre_descriptions = {}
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

            print("**** contents to be sent to AI: *****")
            print(contents)

            # call AI

            # ai_success, response, metadata = self._call_gemini(contents, metadata=True)
            #  response if success else ""

            explanation = response = contents

        # fallback case
        if not ai_success:
            explanation = (
                f"{song.title} is a popular song. Error generating AI explanation"
            )
        elif cold_start:
            # cold start
            # just convert the deterministic exlanation to a natrual sentence
            # user pref, etc
            explanation = f"{song.title} is a popular song. Please listen to more songs first to get personalized explanations."

        assert explanation is not None  # TODO remove this assert

        return "TESTING"


class System:
    """
    Orchestrator that wires together library, users, and recommender.

    Attributes:
        library: SongLibrary instance (owns all songs)
        users: Dictionary mapping user_id to UserProfile objects
        recommender: Recommender instance for computing recommendations
    """

    def __init__(
        self,
        songs_csv_filename: str,
        descriptions_csv_filename: str = "",
        debug=False,
        use_cache: bool = True,
    ):
        """Initialize system with empty library, users dict, and recommender."""
        self.debug = debug
        if debug:
            print(
                f"Song Recommender System initializing with songs from ./data/{songs_csv_filename}"
            )
        try:
            self.library: SongLibrary = SongLibrary(
                songs_csv_filename=songs_csv_filename,
                descriptions_csv_filename=descriptions_csv_filename,
                debug=debug,
                use_cache=use_cache,
            )
            if debug:
                print(
                    f"  Library setup complete. Loaded {len(self.library.songs)} songs. Average:"
                )
                print(self.format_str_vector(self.library.avg_vector))
            self.users: Dict[int, UserProfile] = {}
            self.next_user_id = 0
            self.recommender: Recommender = Recommender(self.library)
            if debug:
                print("  Recommender setup complete.")
        except FileNotFoundError as e:
            print(f"Error initializing system: {e}")
            raise
        if debug:
            print("Song Recommender System initialization complete! Happy Listening!")

    def get_recommendations(self, user_id: int, k: int) -> List[Song]:
        """
        Returns k recommendations for the specified user.
        Orchestrates: user lookup → recommender.recommend_for_user() → results.

        Args:
            user_id: ID of the user to generate recommendations for
            k: Number of recommendations to return

        Returns:
            List of k recommended Song objects
        """
        user = self.users.get(user_id, None)
        if not user:
            print("Error: user not found")
            return []
        return self.recommender.recommend(user, k)

    def display_song(self, song_id: int) -> Dict:
        """
        Returns display-friendly dictionary for a song.
        Calls Song.to_display_dict() for UI presentation.

        Args:
            song_id: The song_id to retrieve

        Returns:
            Dictionary with song metadata for display
        """
        song = self.library.songs.get(song_id, None)
        if not song:
            print("Error: song not found")
            return {}
        return song.to_display_dict()

    def add_user(
        self,
        name: str,
        favorite_genre: str,
        favorite_mood: str,
        target_energy: float | str = 0.5,
        likes_acoustic: bool = False,
    ) -> UserProfile:
        """
        Creates and adds a new user to the system with the next available user_id.

        Args:
            name: User's name
            favorite_genre: User's preferred genre
            favorite_mood: User's preferred mood
            target_energy: Desired energy level for recommendations. Can be a float (0-1)
                or string ("low"=0.2, "medium"=0.5, "high"=0.8). Default 0.5.
            likes_acoustic: Whether user prefers acoustic music (default False)

        Returns:
            The newly created UserProfile
        """
        energy_map = {"low": 0.2, "medium": 0.5, "high": 0.8}

        if isinstance(target_energy, str):
            if target_energy not in energy_map:
                raise ValueError(
                    f"Invalid target_energy string: '{target_energy}'. "
                    f"Must be one of {list(energy_map.keys())}"
                )
            target_energy = energy_map[target_energy]

        user = UserProfile(
            user_id=self.next_user_id,
            name=name,
            favorite_genre=favorite_genre,
            favorite_mood=favorite_mood,
            target_energy=target_energy,
            likes_acoustic=likes_acoustic,
            debug=self.debug,
        )
        self.users[self.next_user_id] = user
        self.next_user_id += 1
        return user

    def format_str_vector(self, vector: np.ndarray) -> str:
        """
        Pretty prints a feature vector with feature names and values.

        Args:
            vector: Numpy array vector to display

        Returns:
            Multi-line string with feature name: value pairs
        """
        avg_vec = self.library.avg_vector
        if len(avg_vec) != len(vector):
            return f"Error: dimension mismatch, expected {len(avg_vec)} but got {len(vector)}"

        lines = []
        for feature_name, idx in self.library.feature_index.items():
            value = vector[idx]

            if feature_name in self.library.genres:
                category = "genre"
            elif feature_name in self.library.moods:
                category = "mood"
            else:
                category = None

            if category:
                lines.append(f"  {feature_name} ({category}): {int(value * 100)}%")
            elif feature_name == "tempo_bpm":
                # TODO can un-normalized since we know the min and max, and used min-max scaling
                lines.append(f"  {feature_name}: {value} (normalized)")
            else:
                lines.append(f"  {feature_name}: {value:.4f}")

        return "\n".join(lines)
