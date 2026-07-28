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
    popfan_ai(system)
    # popfan_ai_nodebug(system)

    # test_contents(system)


if __name__ == "__main__":
    main()


# expected output
r"""
Song Recommender System initializing with songs from ./data/songs2.csv
Loaded songs from cache: c:\Users\isayi\CLASSES\AI110\ai110-module5-applied-ai-system-project\_cache\songs2.csv.pkl
Loaded descriptions from cache: c:\Users\isayi\CLASSES\AI110\ai110-module5-applied-ai-system-project\_cache\descriptions.csv.pkl
  Library setup complete. Loaded 27 songs. Average:
  Country (genre): 3%
  Dance (genre): 7%
  Electronic (genre): 11%
  Hiphop (genre): 14%
  Latin (genre): 3%
  Pop (genre): 29%
  R&B (genre): 18%
  Rap (genre): 3%
  Rock (genre): 7%
  Empowered (mood): 11%
  Grieving (mood): 7%
  Melancholic (mood): 22%
  Playful (mood): 14%
  Romantic (mood): 22%
  Upbeat (mood): 22%
  year: 0.5198
  tempo_bpm: 0.3860 (normalized)
  energy: 0.5978
  valence: 0.5096
  danceability: 0.6274
  acousticness: 0.2267
  Recommender setup complete.
Song Recommender System initialization complete! Happy Listening!
Added user: Poppy (ID: 0)
Preferences: Pop, Upbeat mood

Poppy just listened to truly madly deeply
Poppy just listened to somebody used to know
Poppy just listened to rolling in the deep
deque([9, 8, 26])
Top 3 recommendations:

1. Uptown Funk {'song_id': 1, 'id_num': 1, 'title': 'Uptown Funk', 'artist': 'Mark Ronson feat. Bruno Mars', 'year': 2014, 'genre': 'Pop', 'mood': 'Upbeat', 'energy': 0.86, 'tempo_bpm': 115, 'valence': 0.93, 'danceability': 0.86, 'acousticness': 0.01}
2. Shape of You {'song_id': 3, 'id_num': 3, 'title': 'Shape of You', 'artist': 'Ed Sheeran', 'year': 2017, 'genre': 'Pop', 'mood': 'Playful', 'energy': 0.65, 'tempo_bpm': 96, 'valence': 0.93, 'danceability': 0.83, 'acousticness': 0.58}
3. Girls Like You {'song_id': 5, 'id_num': 5, 'title': 'Girls Like You', 'artist': 'Maroon 5 feat. Cardi B', 'year': 2017, 'genre': 'Pop', 'mood': 'Romantic', 'energy': 0.58, 'tempo_bpm': 124, 'valence': 0.75, 'danceability': 0.85, 'acousticness': 0.09}
******  explanation ai ******
attempting to call ai
success= True contents prompt= <role>You are a music recommendation assistant. Your job is to explain, in a warm, conversational tone, why a specific song was recommended the user.</role>
<constraints>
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

<example>
<song_data>
<recommended_song> Rolling in the Deep by Adele, Pop genre, Empowered mood, high energy, mid tempo [Mood Description] Empowered: Bold, driving rhythms with soaring melodies, strong bass, and anthemic builds that make you feel unstoppable. [Genre Description] Pop: Bright, polished production with catchy melodies, simple structures, and hooks that stick in your head instantly.</recommended_song>
<most_similar_history_song> Uptown Funk by Mark Ronson feat. Bruno Mars, Pop genre, Upbeat mood, high energy, mid tempo. [Mood Description] Upbeat: Fast tempos, bright major-key melodies, punchy beats, and an overall high-energy, feel-good bounce.. [Genre Description] Pop: Bright, polished production with catchy melodies, simple structures, and hooks that stick in your head instantly.</most_similar_history_song>
<deterministic_match_data>
Matches user favorites: genre, Low acousticness
Matches user history: energy, tempo, danceability</deterministic_match_data>
</song_data>
</example>

<song_data>
<recommended_song> Shape of You by Ed Sheeran, Pop genre, Playful mood, moderate energy, mid tempo [Mood Description] Playful: Light, bouncy rhythms with bright instrumentation, quirky melodic twists, and an energetic, carefree bounce. [Genre Description] Pop: Bright, polished production with catchy melodies, simple structures, and hooks that stick in your head instantly.</recommended_song>
<most_similar_history_song> Rolling in the Deep by Adele, Pop genre, Empowered mood, high energy, mid tempo. [Mood Description] Empowered: Bold, driving rhythms with soaring melodies, strong bass, and anthemic builds that make you feel unstoppable.. [Genre Description] Pop: Bright, polished production with catchy melodies, simple structures, and hooks that stick in your head instantly.</most_similar_history_song>
<deterministic_match_data>
Matches user favorites: genre
Matches user history: energy, tempo, danceability</deterministic_match_data>
</song_data> metadata= Prompt tokens: 767
Response tokens: 72
Total tokens: 839
Cached tokens: None
Thoughts tokens: None
Model version: gemini-3.5-flash-lite
Response ID: sxdpauDPDfSBz7IPysvtyAE
Candidate 0 - Finish reason: FinishReason.STOP
Candidate 0 - Safety ratings: None
Candidate 0 - Avg logprobs: None
Prompt feedback: None
Function calls: None

expl %
You are going to love "Shape of You" by Ed Sheeran because it shares the same pop genre and mid tempo as your favorite tracks like Adele's "Rolling in the Deep." While your history leans toward an empowered mood, this song brings in a playful vibe featuring light, bouncy rhythms and bright instrumentation while keeping that familiar energy and danceability you enjoy.
expl %
******  END explanation ai ******
"""