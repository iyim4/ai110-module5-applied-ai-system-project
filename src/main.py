"""
Command line runner for the Music Recommender Simulation.

This file helps you quickly run and test your recommender.
"""

from recommender import System


def main() -> None:
    # init system
    system = System("songs2.csv", debug=True)

    # Add example user: pop fan
    pop_fan = system.add_user(
        name="Poppy",
        favorite_genre="pop",
        favorite_mood="energetic",
        target_energy="high",  # target_energy=0.8, also works
        likes_acoustic=False,
    )

    print(f"Added user: {pop_fan.name} (ID: {pop_fan.user_id})")
    print(f"Preferences: {pop_fan.favorite_genre}, {pop_fan.favorite_mood} mood")
    print()

    # Get recommendations for the pop fan
    recommendations = system.get_recommendations(pop_fan.user_id, k=3)

    print("Top 3 recommendations:\n")
    for i, song in enumerate(recommendations, 1):
        print(f"{i}. {song.title} - {song.artist}")
        explanation = system.recommender.explain_recommendation(pop_fan, song)
        print(explanation)
        print()

    # listen to 3 songs
    pop_fan.add_to_history(recommendations[0].title, recommendations[0].id_num)
    pop_fan.add_to_history(recommendations[1].title, recommendations[1].id_num)
    pop_fan.add_to_history(recommendations[2].title, recommendations[2].id_num)
    print()

    # Get recommendations for the pop fan, again
    recommendations = system.get_recommendations(pop_fan.user_id, k=3)

    print("Top 3 recommendations:\n")
    for i, song in enumerate(recommendations, 1):
        print(f"{i}. {song.title} - {song.artist}")
        explanation = system.recommender.explain_recommendation(pop_fan, song)
        print(explanation)
        print()


if __name__ == "__main__":
    main()
