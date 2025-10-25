"""
WEXLEY - Main application entry point
"""

import asyncio
import logging
from pathlib import Path

from wexley.core.config import Config
from wexley.core.agent import WexleyAgent
from wexley.core.voice_in import VoiceInput
from wexley.core.voice_out import VoiceOutput
from wexley.utils.audio_ducking import AudioDucker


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
    config = Config()
    agent = WexleyAgent(config.to_dict())

    # Create the ducker
    audio_ducker = AudioDucker()

    # Pass the ducker to voice components
    voice_in = VoiceInput(config.to_dict(), audio_ducker=audio_ducker)
    voice_out = VoiceOutput(
        api_key=config.ELEVENLABS_API_KEY,
        voice_id=config.ELEVENLABS_VOICE_ID,
        audio_ducker=audio_ducker
    )

    # Start the playback loop
    voice_out.start_playback_loop()

    # Welcome message
    await voice_out.speak("WEXLEY online. Ready when you are.")

    # Start voice input loop
    try:
        # --- UPDATED THIS CALL ---
        await voice_in.start_listening(
            agent=agent,
            callback=agent.stream_with_callback,
            voice_out=voice_out
        )
    except KeyboardInterrupt:
        logger.info("Shutting down WEXLEY...")
        voice_in.stop_listening()
        await voice_out.cleanup()


if __name__ == "__main__":
    asyncio.run(main())