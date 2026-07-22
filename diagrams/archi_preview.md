```mermaid
%%{init: {'theme': 'auto'}}%%
graph TD
    A["👤 User Input<br/>(Preferences, History)"] -->|feeds| B["User Profile<br/>(User Preferences<br/>& Listening History)"]

    C["🎵 Data Source<br/>(CSV: Songs)"] -->|loads| D["Song Library<br/>(Song Collection<br/>& Features)"]

    B -->|user data| E["Recommender<br/>(Similarity Engine<br/>& Ranking)"]
    D -->|song features| E

    E -->|computes| F["Recommendations<br/>(Top K Songs<br/>+ Explanations)"]

    F -->|displays| G["📊 Output<br/>(Recommended Songs)"]

    E -->|processes| H["Vector Similarity<br/>(Cosine Similarity)"]
    H -->|weights features| E

    B -.->|history context| H
    D -.->|feature weights| H

    style A fill:#4A90E2,stroke:#2E5C8A,color:#fff
    style G fill:#7ED321,stroke:#5CA010,color:#fff
    style E fill:#F5A623,stroke:#C77F1B,color:#fff
    style H fill:#7B68EE,stroke:#5A4DB3,color:#fff
    style B fill:#00ACC1,stroke:#00838F,color:#fff
    style D fill:#EC407A,stroke:#AD1457,color:#fff
```