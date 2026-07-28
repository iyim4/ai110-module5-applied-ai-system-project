from dataclasses import dataclass
from collections import deque


MAX_USER_HISTORY_LEN = 10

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

