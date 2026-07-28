"""
Command line runner for the Music Recommender Simulation.

This file helps you quickly run and test your recommender.
"""

from MusixploreSystem import System


def popfan(system: System):

    # Add example user: pop fan
    pop_fan = system.add_user(
        name="Poppy",
        favorite_genre="Pop",
        favorite_mood="Upbeat",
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
        print(f"{i}. {song.title} - {song.artist}", song.to_display_dict())
        # explanation = system.recommender.explain_recommendation(pop_fan, song)
        # print(explanation)
        # print()

    # listen to 3 songs
    pop_fan.add_to_history(recommendations[0].title, recommendations[0].id_num) 
    pop_fan.add_to_history(recommendations[1].title, recommendations[1].id_num) 
    pop_fan.add_to_history(recommendations[2].title, recommendations[2].id_num) 

    
    print()

    # Get recommendations for the pop fan, again
    recommendations = system.get_recommendations(pop_fan.user_id, k=3)

    print("Top 3 recommendations:\n")
    for i, song in enumerate(recommendations, 1):
        print(f"{i}. {song.title}", song.to_display_dict())
        # explanation = system.recommender.explain_recommendation(pop_fan, song)
        # print(explanation)
        # print()
    
    """
    expected order and song id
    uptown funk 1
    shape of you 3
    girls like you 5
    # rolling in the deep, 9
    # somebody used to know, 8
    # truly madly deeply 26
    """


def popfan_ai(system: System):
    # listen in reverse order

    # Add example user: pop fan
    pop_fan = system.add_user(
        name="Poppy",
        favorite_genre="Pop",
        favorite_mood="Upbeat",
        target_energy="high",  # target_energy=0.8, also works
        likes_acoustic=False,
    )

    print(f"Added user: {pop_fan.name} (ID: {pop_fan.user_id})")
    print(f"Preferences: {pop_fan.favorite_genre}, {pop_fan.favorite_mood} mood")
    print()

    # listen
    pop_fan.add_to_history("truly madly deeply", 26) 
    pop_fan.add_to_history("somebody used to know", 8) 
    pop_fan.add_to_history("rolling in the deep", 9) 
    print(pop_fan.history)

    # Get recommendations for the pop fan, again
    recommendations = system.get_recommendations(pop_fan.user_id, k=3)

    print("Top 3 recommendations:\n")
    for i, song in enumerate(recommendations, 1):
        print(f"{i}. {song.title}", song.to_display_dict())
        # explanation = system.recommender.explain_recommendation(pop_fan, song)
        # print(explanation)
        # print()

    print("******  explanation ai ******")
    expl = system.recommender.explain_recommendation_ai(pop_fan, recommendations[1])
    print('expl %')
    print(expl)
    print('expl %')
    print("******  END explanation ai ******")

    
    """
    expected order and song id
    # rolling in the deep, 9
    # somebody used to know, 8
    # truly madly deeply 26
    uptown funk 1
    shape of you 3
    girls like you 5
    """
    

def data_test(system: System):
    # test whether data loads properly

    # genres and moods
    print("genres")
    for name, desc_obj in system.library.genre_descriptions.items():
        print("  ", desc_obj.to_dict())
        # print("  ", name, desc_obj.description_id, desc_obj.name, desc_obj.description)

    print("moods")
    for name, desc_obj in system.library.mood_descriptions.items():
        print("  ", desc_obj.to_dict())
        # print("  ", name, desc_obj.description_id, desc_obj.name, desc_obj.description)

    # songs
    print("songs")
    for _, song in system.library.songs.items():
        print(song.to_display_dict())


def test_contents(system: System):

    # Add example user: pop fan
    pop_fan = system.add_user(
        name="Poppy",
        favorite_genre="Pop",
        favorite_mood="Upbeat",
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
        print(f"{i}. {song.title} - {song.artist}", song.to_display_dict())
        # explanation = system.recommender.explain_recommendation(pop_fan, song)
        # print(explanation)
        # print()

    # listen to 3 songs
    pop_fan.add_to_history(recommendations[0].title, recommendations[0].id_num)
    pop_fan.add_to_history(recommendations[1].title, recommendations[1].id_num)
    pop_fan.add_to_history(recommendations[2].title, recommendations[2].id_num)
    print()

    # Get recommendations for the pop fan, again
    recommendations = system.get_recommendations(pop_fan.user_id, k=3)

    print("Top 3 recommendations:\n")
    for i, song in enumerate(recommendations, 1):
        print(f"{i}. {song.title}", song.to_display_dict())
        # explanation = system.recommender.explain_recommendation(pop_fan, song)
        # print(explanation)
        # print()

    print("explanation ai")
    expl = system.recommender.explain_recommendation_ai(pop_fan, recommendations[0])
    print(expl)


def popfan_ai_nodebug(system: System):
    old_debug_val_sys = system.debug
    old_debug_val_lib = system.library.debug
    old_debug_val_rec = system.recommender.debug
    system.debug = system.library.debug = system.recommender.debug = False
    # listen in reverse order

    # Add example user: pop fan
    pop_fan = system.add_user(
        name="Poppy",
        favorite_genre="Pop",
        favorite_mood="Upbeat",
        target_energy="high",  # target_energy=0.8, also works
        likes_acoustic=False,
    )

    print(f"Added user: {pop_fan.name} (ID: {pop_fan.user_id})")
    print(f"Preferences: {pop_fan.favorite_genre}, {pop_fan.favorite_mood} mood")
    pop_fan.add_to_history("Truly Madly Deeply", 26) 
    pop_fan.add_to_history("Somebody That I Used to Know", 8) 
    pop_fan.add_to_history("Rolling in the Deep", 9) 
    print("History: ", ", ".join([system.library.songs[song_id].title for song_id in pop_fan.history]))

    # Get recommendations for the pop fan
    recommendations = system.get_recommendations(pop_fan.user_id, k=3)

    print("Top 3 recommendations:\n")
    for i, song in enumerate(recommendations, 1):
        print(f"{i}. {song.title}")
        explanation = system.recommender.explain_recommendation_ai(pop_fan, song)
        print('  Explanation: ', explanation)

    """
    expected order and song id
    # rolling in the deep, 9
    # somebody used to know, 8
    # truly madly deeply 26
    uptown funk 1
    shape of you 3
    girls like you 5
    """
    system.debug = old_debug_val_sys
    system.library.debug = old_debug_val_lib
    system.recommender.debug = old_debug_val_rec
    
def main() -> None:
    # init system
    songs = "songs2.csv"
    desc = "descriptions.csv"
    system = System(
        songs_csv_filename=songs, descriptions_csv_filename=desc, debug=True
    )

    # data_test(system)

    # popfan(system)
    # popfan_ai(system)
    popfan_ai_nodebug(system)

    # test_contents(system)


if __name__ == "__main__":
    main()
