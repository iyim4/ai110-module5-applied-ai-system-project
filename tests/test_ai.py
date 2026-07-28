"""
Test AI explanation for music recommendations.

Tests that:
- User is created correctly with specified preferences
- Songs are properly added to user history
- Recommendations are generated
- AI explanations are generated and not empty
"""

import sys
from pathlib import Path

# Add src directory to Python path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

# Import from MusixploreSystem which orchestrates the System
from MusixploreSystem import System


def test_ai_explanation():
    """Test user creation, song history, recommendations, and AI explanation."""

    # Initialize system
    system = System(
        songs_csv_filename="songs2.csv",
        descriptions_csv_filename="descriptions.csv",
        debug=False
    )

    # Create user
    user = system.add_user(
        name="Poppy",
        favorite_genre="Pop",
        favorite_mood="Upbeat",
        target_energy="high",
        likes_acoustic=False,
    )

    # Test: User was created correctly
    assert user.name == "Poppy", f"Expected user name 'Poppy', got '{user.name}'"
    assert user.favorite_genre == "Pop", f"Expected genre 'Pop', got '{user.favorite_genre}'"
    assert user.favorite_mood == "Upbeat", f"Expected mood 'Upbeat', got '{user.favorite_mood}'"
    assert user.likes_acoustic is False, f"Expected likes_acoustic=False, got {user.likes_acoustic}"
    assert user.user_id is not None, "User ID should not be None"
    assert isinstance(user.user_id, int), f"User ID should be int, got {type(user.user_id)}"

    # Add songs to history
    user.add_to_history("Truly Madly Deeply", 26)
    user.add_to_history("Somebody That I Used to Know", 8)
    user.add_to_history("Rolling in the Deep", 9)

    # Test: Songs were added to history correctly
    assert len(user.history) == 3, f"Expected 3 songs in history, got {len(user.history)}"
    assert 26 in user.history, "Song ID 26 should be in history"
    assert 8 in user.history, "Song ID 8 should be in history"
    assert 9 in user.history, "Song ID 9 should be in history"

    # Get recommendations
    recommendations = system.get_recommendations(user.user_id, k=3)

    # Test: Recommendations were returned
    assert recommendations is not None, "Recommendations should not be None"
    assert len(recommendations) == 3, f"Expected 3 recommendations, got {len(recommendations)}"

    # Test: All recommended songs have expected attributes
    for song in recommendations:
        assert hasattr(song, 'title'), "Song should have title attribute"
        assert hasattr(song, 'artist'), "Song should have artist attribute"
        assert song.title is not None, "Song title should not be None"
        assert len(song.title) > 0, "Song title should not be empty"

    # Test: AI explanations are generated and not empty
    for i, song in enumerate(recommendations, 1):
        explanation = system.recommender.explain_recommendation_ai(user, song)
        assert explanation is not None, f"Explanation for song {i} should not be None"
        assert isinstance(explanation, str), f"Explanation for song {i} should be a string, got {type(explanation)}"
        assert len(explanation) > 0, f"Explanation for song {i} should not be empty"
        assert len(explanation) > 10, f"Explanation for song {i} should have meaningful content (len={len(explanation)})"


if __name__ == "__main__":
    test_ai_explanation()
    print("✓ All tests passed!")
