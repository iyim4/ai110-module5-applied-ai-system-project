from typing import List, Dict
from pathlib import Path
from dataclasses import dataclass, asdict
from dotenv import load_dotenv

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
import csv
import pickle

load_dotenv()  # needed to access env variables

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
        self.unique_id = unique_id

        if self.debug:
            if missing:
                print(
                    "  Warning! Missing description data (in songs but not descriptions):",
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
        if name not in self.genre_descriptions:
            # create an on-the-spot placeholder
            self.genre_descriptions[name] = Description(self.unique_id, name=name, type='genre', description=self.DEFAULT_DESCRIPTION)
            self.unique_id += 1
        
        return self.genre_descriptions.get(name)

    def get_description_for_mood(self, name: str):
        if self.debug and (name not in self.mood_descriptions):
            print(
                "get_description_for_genre ERROR! mood ", name, "not in descriptions!!"
            )
        return self.mood_descriptions.get(name, self.DEFAULT_DESCRIPTION)

