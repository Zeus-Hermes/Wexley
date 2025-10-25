"""
Voice output using OpenAI TTS - much faster than ElevenLabs.
"""

import asyncio
import logging
from typing import Optional, Set
from io import BytesIO
from pydub import AudioSegment
from pydub.playback import play
import re
from openai import AsyncOpenAI

logger = logging.getLogger(__name__)


class OpenAIVoiceOutput:
    """Handles voice output via OpenAI TTS (faster than ElevenLabs)."""

    def __init__(self, api_key: str, voice: str = "fable"):
        """
        Initialize OpenAI voice output.

        Args:
            api_key: OpenAI API key
            voice: Voice to use (alloy, echo, fable, onyx, nova, shimmer)
                   'fable' is British accent - perfect for WEXLEY
        """
        self.client = AsyncOpenAI(api_key=api_key)
        self.voice = voice
        self.model = "tts-1"  # Fast model, use tts-1-hd for higher quality
        self.stop_flag = False
        self.is_speaking = False  # Track if currently playing audio
        self.audio_queue = asyncio.Queue()
        self.playback_task = None
        self.generation_tasks: Set[asyncio.Task] = set()

        # For maintaining sentence order
        self.sequence_number = 0
        self.pending_audio = {}  # {sequence: audio_data}
        self.next_to_play = 0
        self.sequence_lock = asyncio.Lock()

        logger.info(f"OpenAI voice output initialized with voice: {voice}")

    def start_playback_loop(self):
        """Start the audio playback loop in background."""
        if self.playback_task is None or self.playback_task.done():
            self.playback_task = asyncio.create_task(self._playback_loop())

    async def _playback_loop(self):
        """Continuously play audio from the queue."""
        while True:
            try:
                audio_data = await self.audio_queue.get()
                if audio_data is None:  # Poison pill
                    break

                if self.stop_flag:
                    self.audio_queue.task_done()
                    continue

                # Mark as speaking
                self.is_speaking = True

                # Play audio in thread pool
                loop = asyncio.get_event_loop()
                await loop.run_in_executor(None, self._play_audio_data, audio_data)

                self.is_speaking = False
                self.audio_queue.task_done()

            except Exception as e:
                logger.error(f"Error in playback loop: {e}")
                self.is_speaking = False

    def _play_audio_data(self, audio_data: bytes):
        """Play audio data (blocking)."""
        try:
            audio = AudioSegment.from_mp3(BytesIO(audio_data))
            play(audio)
        except Exception as e:
            logger.error(f"Audio playback error: {e}")

    async def speak_chunk(self, text: str):
        """Queue a text chunk for speech (non-blocking)."""
        if not text or not text.strip():
            return

        # Auto-resume if stopped
        if self.stop_flag:
            self.resume()

        clean_text = self._clean_text(text)
        if not clean_text:
            return

        logger.info(f"Queueing speech: {clean_text[:30]}...")

        # Assign sequence number
        async with self.sequence_lock:
            seq = self.sequence_number
            self.sequence_number += 1

        # Generate audio in background with sequence
        task = asyncio.create_task(self._generate_and_queue(clean_text, seq))
        self.generation_tasks.add(task)
        task.add_done_callback(self.generation_tasks.discard)

    async def _generate_and_queue(self, text: str, sequence: int):
        """Generate audio and add to queue in correct order."""
        try:
            audio_data = await self._generate_audio(text)
            if audio_data and not self.stop_flag:
                # Store audio with its sequence number
                async with self.sequence_lock:
                    self.pending_audio[sequence] = audio_data

                    # Queue any consecutive sequences that are ready
                    while self.next_to_play in self.pending_audio:
                        ready_audio = self.pending_audio.pop(self.next_to_play)
                        await self.audio_queue.put(ready_audio)
                        self.next_to_play += 1
        except Exception as e:
            logger.error(f"Error generating audio: {e}")

    async def _generate_audio(self, text: str) -> Optional[bytes]:
        """Generate audio from text using OpenAI TTS."""
        try:
            response = await self.client.audio.speech.create(
                model=self.model,
                voice=self.voice,
                input=text,
                response_format="mp3",
                speed=1.0
            )
            return response.content
        except Exception as e:
            logger.error(f"OpenAI TTS error: {e}")
            return None

    def _clean_text(self, text: str) -> str:
        """Remove markdown and formatting."""
        text = text.replace("**", "").replace("*", "").replace("#", "")
        text = re.sub(r'^\d+\.\s+', '', text, flags=re.MULTILINE)
        text = " ".join(text.split())
        return text.strip()

    def stop(self):
        """Stop all speech immediately."""
        self.stop_flag = True

        # Cancel pending tasks
        for task in self.generation_tasks:
            if not task.done():
                task.cancel()
        self.generation_tasks.clear()

        # Clear queue
        while not self.audio_queue.empty():
            try:
                self.audio_queue.get_nowait()
                self.audio_queue.task_done()
            except:
                break

        # Reset sequence tracking
        self.pending_audio.clear()

        logger.info("Voice output stopped")

    def resume(self):
        """Resume voice output after stop."""
        self.stop_flag = False
        logger.info("Voice output resumed")

    async def wait_until_done(self):
        """Wait for all audio to finish."""
        if self.generation_tasks:
            await asyncio.gather(*self.generation_tasks, return_exceptions=True)
        await self.audio_queue.join()

    async def cleanup(self):
        """Clean up resources."""
        self.stop()
        await self.audio_queue.put(None)
        if self.playback_task:
            await self.playback_task
        logger.info("Voice output cleaned up")