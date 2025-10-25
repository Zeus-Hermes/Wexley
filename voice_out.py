# wexley/core/voice_out.py
"""
Voice output handling - text-to-speech via ElevenLabs.
Queue-based, interruptible (barge-in), with audio ducking support.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Optional, Dict
import aiohttp
from io import BytesIO
from pydub import AudioSegment
from pydub.playback import play
import re

try:
    # Prefer relative import when used inside the wexley package
    from .audio_ducking import AudioDucker
except Exception:
    # Fallback if imported via absolute path elsewhere
    from wexley.utils.audio_ducking import AudioDucker  # type: ignore

logger = logging.getLogger(__name__)


class VoiceOutput:
    """Handles voice output via ElevenLabs TTS with ordered streaming and barge-in."""

    def __init__(self, api_key: str, voice_id: str, audio_ducker: Optional[AudioDucker] = None):
        self.api_key = api_key
        self.voice_id = voice_id
        self.audio_ducker = audio_ducker

        self.is_speaking = False
        self.stop_flag = False

        # Playback + generation coordination
        self.audio_queue: asyncio.Queue[Optional[bytes]] = asyncio.Queue()
        self.playback_task: Optional[asyncio.Task] = None
        self.generation_tasks: set[asyncio.Task] = set()

        # Maintain output order
        self.sequence_number: int = 0
        self.pending_audio: Dict[int, bytes] = {}
        self.next_to_play: int = 0
        self.sequence_lock = asyncio.Lock()

        logger.info(f"Voice output initialized with voice: {voice_id}")

    # -----------------------
    # Public control surface
    # -----------------------
    def start_playback_loop(self) -> None:
        """Start the audio playback loop (idempotent)."""
        if self.playback_task is None or self.playback_task.done():
            self.playback_task = asyncio.create_task(self._playback_loop(), name="voice_playback_loop")

    async def speak_chunk(self, text: str) -> None:
        """
        Add a text chunk to be spoken (non-blocking). Use this for streaming responses.
        """
        if not text or not text.strip():
            return

        # Auto-resume if previously stopped
        if self.stop_flag:
            self.resume()

        # Prevent VAD from kicking in while we’re generating
        self.is_speaking = True

        clean_text = self._clean_text(text)
        if not clean_text:
            return

        logger.info(f"Queueing speech: {clean_text[:48]}...")

        # Assign ordered sequence
        async with self.sequence_lock:
            seq = self.sequence_number
            self.sequence_number += 1

        task = asyncio.create_task(self._generate_and_queue(clean_text, seq), name=f"tts_gen_{seq}")
        self.generation_tasks.add(task)
        task.add_done_callback(self.generation_tasks.discard)

    async def speak(self, text: str) -> None:
        """
        Synchronous one-shot speak (awaits generation then plays).
        Handy for greetings or short confirmations.
        """
        if not text or not text.strip():
            return

        clean_text = self._clean_text(text)
        if not clean_text:
            return

        if self.audio_ducker:
            self.audio_ducker.duck()

        self.is_speaking = True
        self.stop_flag = False

        logger.info(f"Speaking: {clean_text[:64]}...")

        try:
            audio_data = await self._generate_audio(clean_text)
            if audio_data and not self.stop_flag:
                loop = asyncio.get_running_loop()
                await loop.run_in_executor(None, self._play_audio_data, audio_data)
        except Exception as e:
            logger.error(f"Error in voice output: {e}")
        finally:
            self.is_speaking = False
            if self.audio_ducker:
                self.audio_ducker.restore()

    def stop(self) -> None:
        """Immediate barge-in: cancel generation, flush queue, restore system audio."""
        self.stop_flag = True
        self.is_speaking = False

        # Cancel any in-flight generation tasks
        for task in list(self.generation_tasks):
            if not task.done():
                task.cancel()
        self.generation_tasks.clear()

        # Drain queue
        try:
            while not self.audio_queue.empty():
                _ = self.audio_queue.get_nowait()
                self.audio_queue.task_done()
        except Exception:
            pass

        # Reset sequencing
        self.pending_audio.clear()

        # Restore audio right away
        if self.audio_ducker:
            self.audio_ducker.restore()

        logger.info("Voice output stopped")

    def resume(self) -> None:
        """Allow future chunks to be generated/played."""
        self.stop_flag = False
        logger.info("Voice output resumed")

    async def wait_until_done(self) -> None:
        """Wait for all queued audio to finish playing."""
        await self.audio_queue.join()

    async def cleanup(self) -> None:
        """Terminate playback loop and clear resources."""
        self.stop()
        # Stop playback loop
        await self.audio_queue.put(None)  # poison pill
        if self.playback_task:
            try:
                await self.playback_task
            except asyncio.CancelledError:
                pass
        logger.info("Voice output cleaned up")

    # -----------------------
    # Internal: Playback loop
    # -----------------------
    async def _playback_loop(self) -> None:
        """Continuously consume audio frames from the queue and play them."""
        try:
            while True:
                audio_data = await self.audio_queue.get()
                if audio_data is None:
                    # Shutdown signal
                    self.audio_queue.task_done()
                    break

                if self.stop_flag:
                    self.audio_queue.task_done()
                    continue

                # Duck before the very first segment (or after a gap)
                if not self.is_speaking and self.audio_ducker:
                    self.audio_ducker.duck()

                self.is_speaking = True

                # Play in a thread so we don’t block the event loop
                loop = asyncio.get_running_loop()
                await loop.run_in_executor(None, self._play_audio_data, audio_data)

                self.audio_queue.task_done()

                # If nothing else is queued and no generation is in-flight, restore
                if self.audio_queue.empty() and len(self.generation_tasks) == 0:
                    self.is_speaking = False
                    if self.audio_ducker:
                        self.audio_ducker.restore()
        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.error(f"Error in playback loop: {e}")
            self.is_speaking = False
            if self.audio_ducker:
                self.audio_ducker.restore()

    # -----------------------
    # Internal: TTS generation
    # -----------------------
    async def _generate_and_queue(self, text: str, sequence: int) -> None:
        """Generate audio for a chunk and enqueue it in-order."""
        try:
            audio_data = await self._generate_audio(text)
            if audio_data and not self.stop_flag:
                async with self.sequence_lock:
                    self.pending_audio[sequence] = audio_data
                    # Emit any consecutive ready frames in order
                    while self.next_to_play in self.pending_audio:
                        ready = self.pending_audio.pop(self.next_to_play)
                        await self.audio_queue.put(ready)
                        self.next_to_play += 1
        except asyncio.CancelledError:
            # Silent — common during barge-in
            pass
        except Exception as e:
            logger.error(f"Error generating audio chunk: {e}")

    async def _generate_audio(self, text: str) -> Optional[bytes]:
        """Call ElevenLabs TTS and return MP3 bytes."""
        url = f"https://api.elevenlabs.io/v1/text-to-speech/{self.voice_id}"
        headers = {
            "xi-api-key": self.api_key,
            "Content-Type": "application/json",
            "Accept": "audio/mpeg",
        }
        payload = {
            "text": text,
            # Turbo model -> lowest latency (adjust if you prefer different timbre)
            "model_id": "eleven_turbo_v2_5",
            "voice_settings": {
                "stability": 0.5,
                "similarity_boost": 0.75,
                "style": 0.0,
                "use_speaker_boost": True,
            },
        }

        timeout = aiohttp.ClientTimeout(total=30)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(url, headers=headers, json=payload) as resp:
                if resp.status != 200:
                    try:
                        err = await resp.text()
                    except Exception:
                        err = f"HTTP {resp.status}"
                    logger.error(f"ElevenLabs API error: {err}")
                    return None
                return await resp.read()

    # -----------------------
    # Internal: helpers
    # -----------------------
    def _play_audio_data(self, audio_data: bytes) -> None:
        """Blocking playback (runs in a thread)."""
        try:
            audio = AudioSegment.from_mp3(BytesIO(audio_data))
            play(audio)
        except Exception as e:
            logger.error(f"Audio playback error: {e}")

    @staticmethod
    def _clean_text(text: str) -> str:
        """Remove Markdown/noise that TTS shouldn’t literally speak."""
        # Remove markdown bold/italics and headers symbols
        text = text.replace("**", "").replace("*", "").replace("#", "")
        # Strip numbered-list markers at line starts
        text = re.sub(r'^\d+\.\s+', '', text, flags=re.MULTILINE)
        # Normalize whitespace
        text = " ".join(text.split())
        return text.strip()
