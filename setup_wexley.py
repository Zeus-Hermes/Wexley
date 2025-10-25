#!/usr/bin/env python3
"""
WEXLEY Project Scaffolder
Generates the complete directory structure and boilerplate files for WEXLEY AI assistant.
Run this once in your project root to set everything up.
"""

import os
from pathlib import Path


def create_directory_structure():
    """Creates all necessary directories for WEXLEY project."""

    base_path = Path.cwd()

    directories = [
        # Core system
        "wexley/core",
        "wexley/tools",
        "wexley/models",
        "wexley/utils",

        # Data storage
        "data/store",
        "data/exports",
        "data/cache",
        "data/logs",

        # Tests
        "tests/unit",
        "tests/integration",

        # Config
        "config",

        # Docs
        "docs",
    ]

    print("🏗️  Creating directory structure...")
    for directory in directories:
        dir_path = base_path / directory
        dir_path.mkdir(parents=True, exist_ok=True)
        print(f"   ✓ {directory}")

        # Add __init__.py to Python package directories
        if directory.startswith("wexley") or directory.startswith("tests"):
            init_file = dir_path / "__init__.py"
            if not init_file.exists():
                init_file.write_text('"""WEXLEY package."""\n')


def create_core_files():
    """Creates core Python module files with basic structure."""

    files = {
        "wexley/core/agent.py": '''"""
WEXLEY Agent Loop
Orchestrates reasoning, tool selection, and response generation.
"""

import asyncio
import logging
from typing import Dict, Any, Optional

logger = logging.getLogger(__name__)


class WexleyAgent:
    """Main agent orchestrator for WEXLEY."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.tools = {}
        self.memory = None
        logger.info("WEXLEY agent initialized")

    async def process(self, user_input: str) -> str:
        """
        Process user input and generate response.

        Args:
            user_input: The user's voice input (transcribed)

        Returns:
            Response text to be spoken
        """
        logger.info(f"Processing input: {user_input[:50]}...")

        # TODO: Implement agent loop
        # 1. Parse intent
        # 2. Retrieve relevant memory
        # 3. Plan tool usage
        # 4. Execute tools in parallel
        # 5. Generate response

        return "Agent loop not yet implemented"

    def register_tool(self, name: str, tool: Any):
        """Register a tool for the agent to use."""
        self.tools[name] = tool
        logger.info(f"Registered tool: {name}")
''',

        "wexley/core/prompts.py": '''"""
System prompts and prompt templates for WEXLEY.
"""

SYSTEM_PROMPT = """You are WEXLEY (World EXpert on Lectures and EXtensive Yammering).

Personality:
- British, concise, slightly dry humour
- Helpful but never smug
- Clear and direct communication

Rules:
1. Show your working - explain tool usage stepwise
2. Cite sources for factual claims
3. When uncertain, give best guess + verification method
4. Propose next actions but wait for confirmation
5. Never hallucinate - admit when you don't know

Capabilities:
- File reading, summarization, flashcard generation
- Lecture note processing
- Math calculations and unit conversions
- Music control (Spotify)
- Weather updates
- News briefings
- Memory of user preferences

Voice style: Natural, conversational, efficient. Avoid being wordy.
"""

TOOL_SELECTION_PROMPT = """Given the user's request: "{user_input}"

Available tools: {tools}

Which tool(s) should be used? Think step-by-step.
"""

SUMMARIZE_PROMPT = """Summarize the following content in {format}:

{content}

Focus on: {focus_areas}
"""
''',

        "wexley/core/memory.py": '''"""
Memory system for WEXLEY - vector storage and retrieval.
"""

import logging
from typing import List, Dict, Any, Optional
from pathlib import Path

logger = logging.getLogger(__name__)


class MemoryStore:
    """Manages long-term memory using vector embeddings."""

    def __init__(self, storage_path: Path):
        self.storage_path = storage_path
        self.db = None
        logger.info(f"Memory store initialized at {storage_path}")

    async def ingest(self, content: str, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """
        Ingest content into memory with metadata.

        Args:
            content: Text content to store
            metadata: Associated metadata (source, date, etc.)

        Returns:
            Ingestion report (tokens, chunks, etc.)
        """
        # TODO: Implement chunking and embedding
        logger.info(f"Ingesting content: {len(content)} chars")
        return {"status": "not_implemented"}

    async def retrieve(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Retrieve relevant memory chunks for a query.

        Args:
            query: Search query
            top_k: Number of results to return

        Returns:
            List of relevant chunks with metadata
        """
        # TODO: Implement semantic search
        logger.info(f"Retrieving memory for: {query}")
        return []
''',

        "wexley/core/voice_in.py": '''"""
Voice input handling - wake word detection, VAD, and speech-to-text.
"""

import asyncio
import logging

logger = logging.getLogger(__name__)


class VoiceInput:
    """Handles voice input pipeline."""

    def __init__(self, config: dict):
        self.config = config
        self.is_listening = False
        logger.info("Voice input initialized")

    async def start_listening(self):
        """Start the voice input loop."""
        self.is_listening = True
        logger.info("Started listening for wake word")

        # TODO: Implement wake word detection (Porcupine)
        # TODO: Implement VAD
        # TODO: Stream to Whisper for transcription

        while self.is_listening:
            await asyncio.sleep(0.1)

    def stop_listening(self):
        """Stop listening."""
        self.is_listening = False
        logger.info("Stopped listening")
''',

        "wexley/core/voice_out.py": '''"""
Voice output handling - text-to-speech via ElevenLabs.
"""

import asyncio
import logging
from typing import Optional

logger = logging.getLogger(__name__)


class VoiceOutput:
    """Handles voice output via ElevenLabs TTS."""

    def __init__(self, api_key: str, voice_id: str):
        self.api_key = api_key
        self.voice_id = voice_id
        self.is_speaking = False
        logger.info(f"Voice output initialized with voice: {voice_id}")

    async def speak(self, text: str, streaming: bool = True):
        """
        Convert text to speech and play it.

        Args:
            text: Text to speak
            streaming: If True, stream audio as it generates
        """
        self.is_speaking = True
        logger.info(f"Speaking: {text[:50]}...")

        # TODO: Implement ElevenLabs WebSocket streaming
        # TODO: Play audio chunks as they arrive

        await asyncio.sleep(0.1)  # Placeholder
        self.is_speaking = False

    def stop(self):
        """Stop speaking immediately (for barge-in)."""
        self.is_speaking = False
        logger.info("Voice output stopped")
''',

        "wexley/core/config.py": '''"""
Configuration management for WEXLEY.
"""

import os
from pathlib import Path
from typing import Dict, Any
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


class Config:
    """Configuration container for WEXLEY."""

    # Paths
    BASE_DIR = Path(__file__).parent.parent.parent
    DATA_DIR = BASE_DIR / "data"
    STORE_DIR = DATA_DIR / "store"
    EXPORTS_DIR = DATA_DIR / "exports"
    CACHE_DIR = DATA_DIR / "cache"
    LOGS_DIR = DATA_DIR / "logs"

    # API Keys
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
    ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY", "")
    SPOTIFY_CLIENT_ID = os.getenv("SPOTIFY_CLIENT_ID", "")
    SPOTIFY_CLIENT_SECRET = os.getenv("SPOTIFY_CLIENT_SECRET", "")
    TOMORROW_IO_API_KEY = os.getenv("TOMORROW_IO_API_KEY", "")

    # Model settings
    CHAT_MODEL = os.getenv("CHAT_MODEL", "gpt-4o-mini")
    EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-3-small")
    ELEVENLABS_VOICE_ID = os.getenv("ELEVENLABS_VOICE_ID", "")

    # Voice settings
    WAKE_WORD = os.getenv("WAKE_WORD", "hey wexley")
    VOICE_STREAMING = os.getenv("VOICE_STREAMING", "true").lower() == "true"

    # System settings
    MAX_TOKENS = int(os.getenv("MAX_TOKENS", "2000"))
    TEMPERATURE = float(os.getenv("TEMPERATURE", "0.3"))
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

    @classmethod
    def to_dict(cls) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return {
            key: value for key, value in cls.__dict__.items()
            if not key.startswith("_") and key.isupper()
        }
''',

        "wexley/tools/files.py": '''"""
File operation tools - read, summarize, generate flashcards.
"""

import logging
from pathlib import Path
from typing import Dict, Any, Optional

logger = logging.getLogger(__name__)


class FileTool:
    """Handles file operations."""

    @staticmethod
    async def read_file(path: str) -> Dict[str, Any]:
        """
        Read a file and return its content with metadata.

        Args:
            path: File path

        Returns:
            Dict with content and metadata
        """
        file_path = Path(path)

        if not file_path.exists():
            return {"ok": False, "error": f"File not found: {path}"}

        try:
            content = file_path.read_text()
            return {
                "ok": True,
                "data": {
                    "content": content,
                    "path": str(file_path),
                    "size": len(content),
                    "type": file_path.suffix
                }
            }
        except Exception as e:
            logger.error(f"Error reading file: {e}")
            return {"ok": False, "error": str(e)}

    @staticmethod
    async def summarize(content: str, goal: str = "general") -> Dict[str, Any]:
        """
        Summarize content based on goal.

        Args:
            content: Text to summarize
            goal: Summarization goal (general, lecture, meeting, etc.)

        Returns:
            Summary with key points
        """
        # TODO: Implement LLM-based summarization
        logger.info(f"Summarizing {len(content)} chars with goal: {goal}")
        return {"ok": True, "data": {"summary": "Not yet implemented"}}
''',

        "wexley/tools/spotify.py": '''"""
Spotify integration for music control.
"""

import logging
from typing import Dict, Any, Optional

logger = logging.getLogger(__name__)


class SpotifyTool:
    """Spotify music control."""

    def __init__(self, client_id: str, client_secret: str):
        self.client_id = client_id
        self.client_secret = client_secret
        self.sp = None
        logger.info("Spotify tool initialized")

    async def play(self, query: Optional[str] = None, device: Optional[str] = None) -> Dict[str, Any]:
        """
        Play music on Spotify.

        Args:
            query: Search query or playlist name
            device: Device name to play on

        Returns:
            Operation result
        """
        # TODO: Implement Spotify playback
        logger.info(f"Playing: {query} on {device}")
        return {"ok": True, "data": {"status": "not_implemented"}}
''',

        "wexley/tools/weather.py": '''"""
Weather information via Tomorrow.io API.
"""

import logging
from typing import Dict, Any

logger = logging.getLogger(__name__)


class WeatherTool:
    """Weather information provider."""

    def __init__(self, api_key: str):
        self.api_key = api_key
        logger.info("Weather tool initialized")

    async def get_current(self, location: str = "auto") -> Dict[str, Any]:
        """
        Get current weather.

        Args:
            location: Location string or "auto" for IP-based

        Returns:
            Current weather data
        """
        # TODO: Implement Tomorrow.io API call
        logger.info(f"Getting weather for: {location}")
        return {"ok": True, "data": {"status": "not_implemented"}}
''',

        "app.py": '''"""
WEXLEY - Main application entry point
"""

import asyncio
import logging
from pathlib import Path

from wexley.core.config import Config
from wexley.core.agent import WexleyAgent
from wexley.core.voice_in import VoiceInput
from wexley.core.voice_out import VoiceOutput


# Setup logging
logging.basicConfig(
    level=getattr(logging, Config.LOG_LEVEL),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(Config.LOGS_DIR / "wexley.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


async def main():
    """Main application loop."""
    logger.info("🚀 Starting WEXLEY...")

    # Initialize components
    agent = WexleyAgent(Config.to_dict())
    voice_in = VoiceInput(Config.to_dict())
    voice_out = VoiceOutput(Config.ELEVENLABS_API_KEY, Config.ELEVENLABS_VOICE_ID)

    # Welcome message
    await voice_out.speak("WEXLEY online. Ready when you are, Rishi.")

    # Start voice input loop
    try:
        await voice_in.start_listening()
    except KeyboardInterrupt:
        logger.info("Shutting down WEXLEY...")
        voice_in.stop_listening()


if __name__ == "__main__":
    asyncio.run(main())
''',

        ".env.example": '''# WEXLEY Configuration
# Copy this to .env and fill in your actual keys

# OpenAI
OPENAI_API_KEY=your_openai_key_here
CHAT_MODEL=gpt-4o-mini
EMBED_MODEL=text-embedding-3-small

# ElevenLabs
ELEVENLABS_API_KEY=your_elevenlabs_key_here
ELEVENLABS_VOICE_ID=your_voice_id_here

# Spotify
SPOTIFY_CLIENT_ID=your_spotify_client_id
SPOTIFY_CLIENT_SECRET=your_spotify_client_secret

# Tomorrow.io Weather
TOMORROW_IO_API_KEY=your_tomorrow_io_key

# Voice Settings
WAKE_WORD=hey wexley
VOICE_STREAMING=true

# System
MAX_TOKENS=2000
TEMPERATURE=0.3
LOG_LEVEL=INFO
''',

        "requirements.txt": '''# WEXLEY Dependencies

# Core
python-dotenv==1.0.0
pydantic==2.5.0

# OpenAI
openai==1.12.0

# Voice Processing
sounddevice==0.4.6
numpy==1.26.3
pvporcupine==3.0.0  # Wake word detection

# ElevenLabs
elevenlabs==0.2.26
websockets==12.0

# Spotify
spotipy==2.23.0

# HTTP & Async
httpx==0.26.0
aiohttp==3.9.1

# Vector Store
chromadb==0.4.22

# Document Processing
pypdf==3.17.4
python-docx==1.1.0
markdown==3.5.1

# Database
aiosqlite==0.19.0

# Utilities
python-dateutil==2.8.2
''',

        "README.md": '''# WEXLEY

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
   source .venv/bin/activate  # On Windows: .venv\\Scripts\\activate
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
''',

        ".gitignore": '''# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
.venv/
venv/
ENV/

# IDEs
.idea/
.vscode/
*.swp
*.swo
*~

# Environment
.env
.env.local

# Data
data/store/*
data/cache/*
data/logs/*
data/exports/*

# OS
.DS_Store
Thumbs.db

# Pytest
.pytest_cache/
.coverage

# Distribution
dist/
build/
*.egg-info/
''',
    }

    print("\n📝 Creating core files...")
    for file_path, content in files.items():
        full_path = Path.cwd() / file_path
        full_path.parent.mkdir(parents=True, exist_ok=True)
        full_path.write_text(content)
        print(f"   ✓ {file_path}")


def create_gitkeep_files():
    """Add .gitkeep to empty data directories."""
    data_dirs = [
        "data/store",
        "data/exports",
        "data/cache",
        "data/logs",
    ]

    print("\n📌 Adding .gitkeep files...")
    for directory in data_dirs:
        gitkeep = Path.cwd() / directory / ".gitkeep"
        gitkeep.touch()
        print(f"   ✓ {directory}/.gitkeep")


def main():
    """Run the scaffolder."""
    print("=" * 60)
    print("🤖 WEXLEY Project Scaffolder")
    print("=" * 60)

    try:
        create_directory_structure()
        create_core_files()
        create_gitkeep_files()

        print("\n" + "=" * 60)
        print("✅ WEXLEY project structure created successfully!")
        print("=" * 60)
        print("\n📋 Next steps:")
        print("   1. Copy .env.example to .env and add your API keys")
        print("   2. Run: pip install -r requirements.txt")
        print("   3. Run: python app.py")
        print("\n💡 Check README.md for full documentation")

    except Exception as e:
        print(f"\n❌ Error during setup: {e}")
        raise


if __name__ == "__main__":
    main()