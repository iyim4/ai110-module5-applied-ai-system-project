```mermaid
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

    style A fill:#e1f5ff
    style G fill:#c8e6c9
    style E fill:#fff3e0
    style H fill:#f3e5f5
    style B fill:#e3f2fd
    style D fill:#fce4ec

```