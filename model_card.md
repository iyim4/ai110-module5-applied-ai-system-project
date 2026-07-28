# 🎧 Model Card: Music Recommender Simulation

## 1. Model Name  

 **Musixplore 1.0**  

---

## 2. Intended Use  

This music recommender system suggests songs to users based on their history. It initially assumes the user likes the "most average" song, with a bias towards preferences, if provided. This is intended for real users who want exploration.

## 3. How the Model Works  

- Plain language: Using the features in the dataset, the algorithm converts each song into a number, and finds the two closest numbers to get the two most similar songs.
- Features used: 2 categorical and 5 continuous: genre, mood, energy, tempo_bpm, valence, danceability, acousticness
- User preferences consider genre, mood, energy, and acousticness
- Model uses cosine similarity with tuned feature weights and gradually decaying history bias
    - Cosine Similarity tries to find the most similar songs by representing each song as a vector "arrow" and finding the two closest "arrows" in vector space -- think of the arrow hands on a clock.
    - feature weights are arbitrary values from manual testing (AKA hyperparameter tuning)
    - decaying bias means most recent history matters most, while past history has a smaller impact.
- Starter logic changes included massive overhaul for a well-designed, scalable system. Added support for future ML upgrades 


## 4. Data  

- Synthetically created data using Claude AI.
- **songs2.csv** Dataset of 27 top songs per decade from 1990s, 2000s, and 2010s
    - attributes: id, title, artist, genre, mood, energy, tempo_bpm, valence, danceability, acousticness
- **descriptions.csv** Dataset of brief descriptions of each genre and mood from songs2.csv
    - attributes: id, type, category, description


`songs2.csv` Data Set Averages across 27 songs:
```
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
```

## 5. Strengths  

- The system is great for exploring new songs similar to your listen history. Due to filtering, the suggested songs will never be the ones in history (unless the number of recommendations requested is close to the data set size, which will not happen in real-world scenarios)
- I think the suggestions are in an accurate range
- If the user listens to two very differen songs back-to-back, the decaying history bias will help prevent the history from "averaging out" to not match any song

## 6. Limitations and Bias 

- The recommended songs are heavily biased towards the most recently listened to song, even overpowering user preferences. This can be an issue when the user did not like the most recent song.
- When there are very few songs, recommendations may seem arbitrary

## 7. Evaluation  

- I tested a pop, lofi, and rock fan profiles. See sample output in [a text file output from the test](./tests/test_rec_3.txt) All three seems to like high energy songs, though this may be since the average energy of the dataset was 0.6 (mid-high)
- I looked for exploratory recommendations, in the mind of a listener who wants to hear something new yet enjoyable
- I was suprised at the heavy weighting of the most recently listened to song, which is good since if I hear a song I dislike, I can quickly "remove" that song's influence on my recommendations by listening to a few others

## 8. Future Work  

- ML Analysis and integration! The base code was modified to OOP system, with more encapsulation and clearer responsibilities across the system. Added infrastructure to support future development for machine learning by including sklearn and pandas df as underlying data structures.

## 9. Personal Reflection  

- I loved that this project covered recommender systems, because two of my favorite classes in college were about recommender systems and machine learning.
- I discovered that the bridge between those two topics is very close, which is why much of my recommender infrastructure can easily be modified to support an ML model for deeper analysis or predictions.
- I am very impressed with other music recommendation apps since it is very difficult to create a focused, consistent, algorithm that preserves just enough history to make "good" recommendations
- regarding AI use: based on last project's experience, I used AI far less than before, doing most of the planning myself. Mostly used for tedious implementation or debugging.