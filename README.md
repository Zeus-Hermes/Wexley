# WEXLEY

**W**orld **EX**pert on **L**ectures and **E**xtensive **Y**ammering

A voice-first AI assistant combining JARVIS-like intelligence with Bagsley's British wit.

## Features

- 🎤 Voice-operated with wake word detection
- 🧠 Powered by OpenAI GPT models
- 🗣️ Natural speech via ElevenLabs
- 📚 Lecture summarization & flashcard generation
- 🎵 Spotify music control
- 🌤️ Weather updates
- 📰 News briefings
- 💾 Long-term memory with vector storage
- ⚡ Asynchronous processing for low latency

## Setup

1. **Clone and enter the project:**
   ```bash
   cd WEXLEY[Updated]
   ```

2. **Create virtual environment:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment:**
   ```bash
   cp .env.example .env
   # Edit .env and add your API keys
   ```

5. **Run WEXLEY:**
   ```bash
   python app.py
   ```

## Project Structure

```
WEXLEY[Updated]/
├── wexley/
│   ├── core/           # Core agent logic
│   ├── tools/          # Tool integrations
│   ├── models/         # Data models
│   └── utils/          # Utilities
├── data/
│   ├── store/          # Vector DB storage
│   ├── exports/        # Generated content
│   ├── cache/          # Temporary cache
│   └── logs/           # Application logs
├── tests/              # Unit & integration tests
├── config/             # Configuration files
├── app.py              # Main entry point
└── requirements.txt    # Dependencies
```

## Usage

### Voice Commands

- "Hey WEXLEY, summarize this PDF..."
- "Play evening chill"
- "What's the weather?"
- "Give me the morning headlines"

### Development

Run tests:
```bash
pytest tests/
```

## Roadmap

- [x] Project scaffolding
- [ ] Voice I/O pipeline
- [ ] Agent reasoning loop
- [ ] File tools (read, summarize, flashcards)
- [ ] Spotify integration
- [ ] Weather & news tools
- [ ] Memory system
- [ ] Preference learning

## License

Private project - All rights reserved
