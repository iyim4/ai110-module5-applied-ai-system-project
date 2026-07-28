from typing import List, Dict
import numpy as np
from SongLibrary import SongLibrary, Song
from UserProfile import UserProfile
from recommender import Recommender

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
            self.recommender: Recommender = Recommender(self.library, debug=self.debug)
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
                lines.append(f"  {feature_name}: {value:.4f} (normalized)")
            else:
                lines.append(f"  {feature_name}: {value:.4f}")

        return "\n".join(lines)
