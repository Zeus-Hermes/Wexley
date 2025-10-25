"""
Voice input handling - wake word detection, VAD, and speech-to-text.
With automatic sleep mode after inactivity.
"""

import asyncio
import logging
import pyaudio
import struct
import wave
import tempfile
from pathlib import Path
from openai import AsyncOpenAI
import pvporcupine
from typing import Optional, Callable
from wexley.utils.audio_ducking import AudioDucker
# Import Agent for type hinting, but avoid circular import
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from wexley.core.agent import WexleyAgent

logger = logging.getLogger(__name__)


class VoiceInput:
    """Handles voice input pipeline."""

    def __init__(self, config: dict, audio_ducker: Optional[AudioDucker] = None):
        self.config = config
        self.is_listening = False
        self.is_recording = False
        self.audio_ducker = audio_ducker

        # OpenAI for transcription
        self.openai_client = AsyncOpenAI(api_key=config.get("OPENAI_API_KEY"))

        # Audio settings
        self.sample_rate = 16000
        self.chunk_size = 512
        self.channels = 1

        # Porcupine wake word
        self.porcupine = None
        self.wake_word = config.get("WAKE_WORD", "hey wexley")

        # PyAudio
        self.audio = pyaudio.PyAudio()
        self.stream = None

        logger.info("Voice input initialized")

    def initialize_wake_word(self):
        """Initialize Porcupine wake word detection."""
        try:
            access_key = self.config.get("PORCUPINE_ACCESS_KEY", "")

            if not access_key:
                logger.warning("No Porcupine access key - wake word detection disabled")
                logger.warning("Get free key at: https://console.picovoice.ai/")
                return False

            wake_word_keyword = "computer"

            self.porcupine = pvporcupine.create(
                access_key=access_key,
                keywords=[wake_word_keyword]
            )

            self.wake_word = wake_word_keyword
            logger.info(f"Wake word detection initialized: {self.wake_word}")
            return True

        except Exception as e:
            logger.error(f"Failed to initialize wake word: {e}")
            logger.info("Voice input will work without wake word - press Enter to record")
            return False

    # --- FUNCTION SIGNATURE UPDATED ---
    async def start_listening(self, agent: 'WexleyAgent', callback: Callable, voice_out=None):
        """
        Start the voice input loop.

        Args:
            agent: The WexleyAgent instance (for state checking)
            callback: Async function to call with transcribed text
            voice_out: Voice output instance for barge-in detection (optional)
        """
        self.is_listening = True
        has_wake_word = self.initialize_wake_word()

        logger.info("Voice input started")

        try:
            if has_wake_word:
                # --- PASS AGENT ---
                await self._listen_with_wake_word(agent, callback, voice_out)
            else:
                await self._listen_manual(callback)
        finally:
            self.cleanup()

    # --- FUNCTION SIGNATURE UPDATED ---
    async def _listen_with_wake_word(self, agent: 'WexleyAgent', callback: Callable, voice_out=None):
        """Listen for wake word, then enter continuous conversation mode with inactivity monitoring."""
        self.stream = self.audio.open(
            rate=self.porcupine.sample_rate,
            channels=self.channels,
            format=pyaudio.paInt16,
            input=True,
            frames_per_buffer=self.porcupine.frame_length
        )

        logger.info(f"Listening for wake word: '{self.wake_word}'...")
        print(f"💤 Say '{self.wake_word}' to start conversation\n")

        conversation_active = False
        barge_in_task = None
        inactivity_task = None

        while self.is_listening:
            try:
                if not conversation_active:
                    # Wait for wake word
                    pcm = self.stream.read(self.porcupine.frame_length, exception_on_overflow=False)
                    pcm = struct.unpack_from("h" * self.porcupine.frame_length, pcm)

                    keyword_index = self.porcupine.process(pcm)

                    if keyword_index >= 0:
                        logger.info("Wake word detected! Entering conversation mode")
                        print("\n✅ Conversation mode active - just start speaking!")
                        print("   (Press ` to interrupt)\n")
                        conversation_active = True

                        # --- SIMPLIFIED LOGIC ---
                        # Activate conversation state
                        agent.conversation_state.activate()

                        # Start interrupt key monitor
                        if voice_out:
                            barge_in_task = asyncio.create_task(
                                self._monitor_interrupt_key(voice_out)
                            )

                        # Start inactivity monitor
                        inactivity_task = asyncio.create_task(
                            self._monitor_inactivity(agent, voice_out)
                        )

                        # Small delay to let wake word audio clear
                        await asyncio.sleep(0.5)
                    else:
                        await asyncio.sleep(0.01)
                else:
                    # Continuous conversation mode
                    print("🎤 Listening...", end="\r", flush=True)

                    # Wait for voice output to finish
                    while voice_out and voice_out.is_speaking:
                        await asyncio.sleep(0.1)

                    audio_data = await self._record_with_vad(voice_out)

                    if audio_data:
                        # Transcribe
                        text = await self._transcribe(audio_data)

                        if text:
                            # Update activity
                            agent.conversation_state.update_activity()

                            # Process the input
                            await callback(text)

                            # --- SIMPLIFIED LOGIC ---
                            # Check if agent signaled to go to sleep
                            if not agent.conversation_state.is_active:
                                logger.info("Agent signaled sleep mode")
                                print("\n💤 Going to sleep. Say the wake word to wake me up.\n")
                                conversation_active = False

                                # Stop monitoring tasks
                                if barge_in_task:
                                    barge_in_task.cancel()
                                    barge_in_task = None
                                if inactivity_task:
                                    inactivity_task.cancel()
                                    inactivity_task = None

                                continue

                    await asyncio.sleep(0.1)

            except Exception as e:
                logger.error(f"Error in wake word loop: {e}")
                await asyncio.sleep(0.1)

        # Clean up tasks
        if barge_in_task:
            barge_in_task.cancel()
        if inactivity_task:
            inactivity_task.cancel()

    async def _monitor_inactivity(self, agent, voice_out):
        """
        Monitor for inactivity and auto-sleep after timeout.
        """
        INACTIVITY_WARNING_TIME = 120  # 2 minutes
        INACTIVITY_SLEEP_TIME = 130     # 2 minutes 10 seconds

        logger.info("Inactivity monitoring started")

        while self.is_listening and agent.conversation_state.is_active:
            try:
                idle_time = agent.conversation_state.get_idle_time()

                # Send warning after 2 minutes
                if idle_time >= INACTIVITY_WARNING_TIME and not agent.conversation_state.inactivity_warning_sent:
                    logger.info("Inactivity warning - 2 minutes idle")
                    warning = "Oi, you still there? Going to sleep in 10 seconds..."

                    if voice_out:
                        await voice_out.speak_chunk(warning)

                    agent.conversation_state.inactivity_warning_sent = True

                # Auto-sleep after 2:10
                if idle_time >= INACTIVITY_SLEEP_TIME:
                    logger.info("Auto-sleeping due to inactivity")
                    farewell = "Right, going to sleep then."

                    if voice_out:
                        await voice_out.speak_chunk(farewell)
                        await voice_out.wait_until_done()

                    # Deactivate conversation
                    agent.conversation_state.deactivate()
                    break

                await asyncio.sleep(1)  # Check every second

            except Exception as e:
                logger.error(f"Inactivity monitoring error: {e}")
                await asyncio.sleep(1)

    async def _monitor_interrupt_key(self, voice_out):
        """Monitor for backtick (`) key press to interrupt WEXLEY."""
        logger.info("Interrupt key (`) monitoring started")

        try:
            from pynput import keyboard

            interrupt_pressed = False

            def on_press(key):
                nonlocal interrupt_pressed
                try:
                    if hasattr(key, 'char') and key.char == '`':
                        interrupt_pressed = True
                except AttributeError:
                    pass

            listener = keyboard.Listener(on_press=on_press)
            listener.start()

            while self.is_listening:
                try:
                    if interrupt_pressed:
                        if voice_out.is_speaking:
                            logger.info("⚡ INTERRUPT KEY PRESSED! Stopping voice output")
                            voice_out.stop()
                            print("\n⚡ Interrupted! Speak now...\n")

                        interrupt_pressed = False
                        await asyncio.sleep(0.5)

                    await asyncio.sleep(0.05)

                except Exception as e:
                    logger.error(f"Interrupt monitoring error: {e}")
                    await asyncio.sleep(0.1)

            listener.stop()

        except ImportError:
            logger.warning("pynput not installed - interrupt key disabled")
        except Exception as e:
            logger.error(f"Failed to start interrupt monitoring: {e}")

    async def _listen_manual(self, callback):
        """Manual mode - press Enter to record."""
        logger.info("📢 Manual voice mode - No wake word needed")
        print("📢 Manual voice mode - No wake word needed")
        print("   Press Enter to start recording\n")

        while self.is_listening:
            try:
                print("Press Enter to start recording: ", end="", flush=True)
                await asyncio.get_event_loop().run_in_executor(None, input)

                print("\n🎤 Recording... (press Enter when done speaking)")
                logger.info("Started recording")

                # DUCK AUDIO
                if self.audio_ducker:
                    self.audio_ducker.duck()

                audio_data = await self._record_audio_manual()
                logger.info(f"Recorded {len(audio_data)} bytes of audio")

                # RESTORE AUDIO
                if self.audio_ducker:
                    self.audio_ducker.restore()

                if audio_data:
                    print("🔄 Transcribing...")
                    logger.info("Sending to Whisper for transcription")
                    text = await self._transcribe(audio_data)

                    if text:
                        print(f"✓ Transcribed: {text}\n")
                        logger.info(f"Calling callback with: {text}")
                        await callback(text)
                    else:
                        print("❌ No speech detected\n")
                        logger.warning("Transcription returned empty")
                else:
                    print("❌ No audio recorded\n")
                    logger.warning("No audio data captured")

            except KeyboardInterrupt:
                logger.info("KeyboardInterrupt - exiting manual mode")
                break
            except Exception as e:
                logger.error(f"Error in manual mode: {e}", exc_info=True)
                print(f"❌ Error: {e}\n")

    async def _record_with_vad(self, voice_out=None) -> bytes:
        """
        Record audio with Voice Activity Detection.
        Starts recording when speech detected, stops after silence.
        """
        frames = []

        # VAD parameters
        silence_threshold = 500
        min_speech_frames = 10
        silence_duration = 2.0
        max_duration = 25.0

        speech_started = False
        silence_frames = 0
        max_silence_frames = int(silence_duration * self.sample_rate / self.chunk_size)
        max_frames = int(max_duration * self.sample_rate / self.chunk_size)

        frame_count = 0

        while self.is_listening and frame_count < max_frames:
            try:
                data = self.stream.read(self.chunk_size, exception_on_overflow=False)

                audio_array = struct.unpack_from(f"{self.chunk_size}h", data)
                audio_level = max(abs(x) for x in audio_array)

                is_speech = audio_level > silence_threshold

                if is_speech:
                    if not speech_started:
                        speech_started = True
                        logger.info("Speech detected, recording...")
                        # DUCK AUDIO
                        if self.audio_ducker:
                            self.audio_ducker.duck()

                    silence_frames = 0
                    frames.append(data)
                else:
                    if speech_started:
                        silence_frames += 1
                        frames.append(data)

                        if silence_frames >= max_silence_frames:
                            logger.info("Silence detected, stopping recording")
                            # RESTORE AUDIO
                            if self.audio_ducker:
                                self.audio_ducker.restore()
                            break

                frame_count += 1
                await asyncio.sleep(0.01)

            except Exception as e:
                logger.error(f"VAD recording error: {e}")
                break

        # Ensure volume is restored if recording stops for other reasons
        if speech_started and self.audio_ducker:
            self.audio_ducker.restore()

        if not speech_started or len(frames) < min_speech_frames:
            return b""

        audio_data = b"".join(frames)
        logger.info(f"Recorded {len(frames)} frames with VAD")
        return audio_data

    async def _record_audio_manual(self) -> bytes:
        """Record audio until user presses Enter again."""
        frames = []

        logger.info("Opening audio stream for manual recording")

        try:
            stream = self.audio.open(
                rate=self.sample_rate,
                channels=self.channels,
                format=pyaudio.paInt16,
                input=True,
                frames_per_buffer=self.chunk_size
            )
            logger.info("Audio stream opened successfully")
        except Exception as e:
            logger.error(f"Failed to open audio stream: {e}")
            print(f"❌ Microphone error: {e}")
            return b""

        recording = True

        def stop_recording():
            nonlocal recording
            input()
            recording = False
            logger.info("Stop signal received")

        loop = asyncio.get_event_loop()
        stop_task = loop.run_in_executor(None, stop_recording)

        chunk_count = 0
        while recording and self.is_listening:
            try:
                data = stream.read(self.chunk_size, exception_on_overflow=False)
                frames.append(data)
                chunk_count += 1
                await asyncio.sleep(0.01)
            except Exception as e:
                logger.error(f"Recording error: {e}")
                break

        logger.info(f"Recorded {chunk_count} chunks")

        stream.stop_stream()
        stream.close()

        print("✓ Recording stopped")

        if not frames:
            logger.warning("No frames recorded")
            return b""

        audio_data = b"".join(frames)
        logger.info(f"Total audio size: {len(audio_data)} bytes")
        return audio_data

    async def _transcribe(self, audio_data: bytes) -> str:
        """Transcribe audio using OpenAI Whisper."""
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
                temp_path = temp_file.name

                with wave.open(temp_path, 'wb') as wav_file:
                    wav_file.setnchannels(self.channels)
                    wav_file.setsampwidth(self.audio.get_sample_size(pyaudio.paInt16))
                    wav_file.setframerate(self.sample_rate)
                    wav_file.writeframes(audio_data)

            with open(temp_path, 'rb') as audio_file:
                transcript = await self.openai_client.audio.transcriptions.create(
                    model="whisper-1",
                    file=audio_file,
                    language="en"
                )

            Path(temp_path).unlink(missing_ok=True)

            text = transcript.text.strip()
            logger.info(f"Transcribed: {text}")
            return text

        except Exception as e:
            logger.error(f"Transcription error: {e}")
            return ""

    def stop_listening(self):
        """Stop listening."""
        self.is_listening = False
        logger.info("Stopped listening")

    def cleanup(self):
        """Clean up resources."""
        if self.stream:
            try:
                self.stream.stop_stream()
                self.stream.close()
            except:
                pass

        if self.porcupine:
            self.porcupine.delete()

        if self.audio:
            self.audio.terminate()

        logger.info("Voice input cleaned up")