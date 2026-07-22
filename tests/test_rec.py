"""
Test the music recommender system with three distinct user profiles.

Tests user preference profiles (Pop Fan, Lofi Fan, Rock Fan) by:
- Creating users with different genre, mood, and energy preferences
- Getting recommendations before listening to any songs
- Simulating listening to 3 recommended songs
- Getting recommendations again to observe how preferences evolve
"""

import sys
from pathlib import Path

# Add src directory to Python path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from recommender import System

USER_PROFILES = {
    "pop_fan": {
        "name": "Poppy",
        "favorite_genre": "pop",
        "favorite_mood": "energetic",
        "target_energy": "high",
        "likes_acoustic": False,
    },
    "lofi_fan": {
        "name": "Chilly",
        "favorite_genre": "lofi",
        "favorite_mood": "relaxed",
        "target_energy": "low",
        "likes_acoustic": True,
    },
    "rock_fan": {
        "name": "Rocky",
        "favorite_genre": "rock",
        "favorite_mood": "intense",
        "target_energy": "high",
        "likes_acoustic": False,
    },
}


def test_user_profile(system: System, profile_key: str) -> None:
    profile = USER_PROFILES[profile_key]

    # Add user
    user = system.add_user(**profile)
    print(f"{'='*60}")
    print(f"User Profile: {profile_key.upper()}")
    print(f"{'='*60}")
    print(f"Name: {user.name}")
    print(f"Preferences: {user.favorite_genre} genre, {user.favorite_mood} mood")
    print(f"Target Energy: {user.target_energy}")
    print(f"Likes Acoustic: {user.likes_acoustic}")
    print()

    # Get recommendations before listening
    print("--- BEFORE LISTENING TO SONGS ---")
    k = 5
    recommendations = system.get_recommendations(user.user_id, k=k)
    print(f"Top {k} recommendations:\n")
    for i, song in enumerate(recommendations, 1):
        print(f"{i}. {song.title} - {song.artist}")
        explanation = system.recommender.explain_recommendation(user, song)
        print(explanation)
        print()

    # Listen to k songs
    for rec in recommendations:
        user.add_to_history(rec.title, rec.id_num)

    # Get recommendations after listening
    print(f"\n--- AFTER LISTENING TO {k} SONGS ---")
    recommendations = system.get_recommendations(user.user_id, k=k)
    print(f"Top {k} recommendations:\n")
    for i, song in enumerate(recommendations, 1):
        print(f"{i}. {song.title} - {song.artist}")
        explanation = system.recommender.explain_recommendation(user, song)
        print(explanation)
        print()


def main() -> None:
    # init system
    system = System("songs.csv", debug=True)

    # Test all user profiles
    for profile_key in USER_PROFILES.keys():
        test_user_profile(system, profile_key)


if __name__ == "__main__":
    main()
