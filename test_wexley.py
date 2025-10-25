#!/usr/bin/env python3
"""
WEXLEY Test Console - supports both text and voice input
Run this to test the agent with keyboard or microphone
"""

import asyncio
import sys
import logging
from pathlib import Path
import os
# Removed duplicate imports

# Silence warnings
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTHONWARNINGS"] = "ignore"

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from wexley.core.agent import WexleyAgent
from wexley.core.config import Config
from wexley.core.voice_in import VoiceInput

# Option 1: OpenAI Voice (fable - British accent)
# from wexley.core.voice_out_openai import OpenAIVoiceOutput

# Option 2: ElevenLabs Voice (more natural, requires API key)
from wexley.core.voice_out import VoiceOutput
from wexley.utils.audio_ducking import AudioDucker

# Setup logging
logging.basicConfig(
    level=logging.INFO, # Changed to INFO to see agent logs
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__) # Added logger instance

# Colors for terminal output
class Colors:
    BLUE = '\033[94m'; GREEN = '\033[92m'; YELLOW = '\033[93m'; RED = '\033[91m'; END = '\033[0m'; BOLD = '\033[1m'


async def main():
    """Main function"""
    config = Config()
    audio_ducker = AudioDucker()
    agent = WexleyAgent(config.to_dict())
    voice_out = VoiceOutput(
        api_key=config.ELEVENLABS_API_KEY,
        voice_id=config.ELEVENLABS_VOICE_ID,
        audio_ducker=audio_ducker
    )
    voice_out.start_playback_loop()

    # Start Background Tasks
    agent.start_background_tasks(voice_out)

    print("=" * 60)
    print(f"{Colors.BOLD}🤖 WEXLEY Test Console{Colors.END}")
    print("=" * 60)
    print("Input modes:")
    print("  [T] Text mode - Type your messages")
    print("  [V] Voice mode - Speak to WEXLEY")
    print("\nCommands (text mode):")
    print("  'exit' or 'quit' - Exit the program")
    print("  'clear' - Clear conversation history")
    print("  'history' - Show conversation history")
    print("  'voice' - Switch to voice mode")
    print("  'mute' - Toggle voice output on/off")
    print("=" * 60)

    mode = input("\nChoose mode [T]ext or [V]oice (default: T): ").strip().lower()

    try:
        if mode == 'v':
            print("\nVoice mode selected.")
            await run_voice_mode(agent, voice_out, config, audio_ducker)
        else:
            print("\nText mode selected.")
            await run_text_mode(agent, voice_out)
    finally:
         # --- ADDED CLEANUP ---
         logger.info("Cleaning up agent resources...")
         await agent.cleanup()
         # Explicitly cleanup voice_out too
         if voice_out: # Check if it was initialized
              logger.info("Cleaning up voice output resources...")
              await voice_out.cleanup()
         logger.info("Cleanup complete.")


async def run_text_mode(agent, voice_out):
    """Run in text input mode"""
    voice_enabled = True
    greeting = await agent.greet()
    print(f"\n{Colors.GREEN}WEXLEY:{Colors.END} {greeting}")
    if voice_enabled: await voice_out.speak_chunk(greeting)

    while True:
        try:
            # Use run_in_executor for input to avoid blocking asyncio loop
            user_input = await asyncio.get_event_loop().run_in_executor(
                None, lambda: input(f"\n{Colors.BLUE}You:{Colors.END} ")
            )
            user_input = user_input.strip()

            if not user_input: continue
            if user_input.lower() in ['exit', 'quit']: print("\nGoodbye!"); break
            if user_input.lower() == 'clear': agent.clear_history(); print("History cleared."); continue
            if user_input.lower() == 'history':
                history = agent.get_history()
                if history:
                    print("\nConversation History:")
                    if isinstance(history, list) and len(history) > 0 and hasattr(history[0], 'role'):
                        for msg in history:
                             role = msg.role
                             content = msg.parts[0].text if msg.parts else "[Function Call/No Text]"
                             print(f"  {role}: {content[:100]}...")
                    else: print(f"  {history}") # Fallback
                else: print("No history yet.")
                continue
            if user_input.lower() == 'mute':
                voice_enabled = not voice_enabled; status = "enabled" if voice_enabled else "disabled"
                print(f"Voice output {status}");
                if not voice_enabled: voice_out.stop()
                continue

            response_text = ""
            async def voice_callback(text: str):
                nonlocal response_text
                response_text += text + " "
                if voice_enabled: await voice_out.speak_chunk(text)

            print(f"{Colors.GREEN}WEXLEY:{Colors.END} ", end='', flush=True)
            await agent.stream_with_callback(user_input, voice_callback)
            print(response_text.strip()) # Print full text response
            if voice_enabled: await voice_out.wait_until_done() # Wait for speech

        except KeyboardInterrupt: print("\n\nGoodbye!"); break
        except Exception as e:
             print(f"\n{Colors.RED}Error:{Colors.END} {e}")
             import traceback
             traceback.print_exc() # Show full traceback for debugging


async def run_voice_mode(agent, voice_out, config, audio_ducker):
    """Run in voice input mode"""
    voice_in = VoiceInput(config.to_dict(), audio_ducker=audio_ducker)
    greeting = await agent.greet()
    print(f"\n{Colors.GREEN}WEXLEY:{Colors.END} {greeting}")
    await voice_out.speak_chunk(greeting); await voice_out.wait_until_done()
    print("\nVoice mode active. Speak to WEXLEY!")

    async def process_input(transcription: str):
        print(f"\n{Colors.YELLOW}📝 You said:{Colors.END} {transcription}")
        response_text = ""
        async def voice_callback(text: str):
            nonlocal response_text
            if not response_text: print(f"{Colors.GREEN}WEXLEY:{Colors.END} ", end='', flush=True)
            print(text, end=' ', flush=True); response_text += text + " "; await voice_out.speak_chunk(text)
        try:
            await agent.stream_with_callback(transcription, voice_callback); print()
        except Exception as e:
            error_msg = f"Processing error: {e}"; print(f"\n{Colors.RED}{error_msg}{Colors.END}")
            await voice_out.speak_chunk(error_msg)

    # Make sure voice_in cleanup is handled if start_listening exits unexpectedly
    try:
        await voice_in.start_listening(agent, process_input, voice_out)
    finally:
        logger.info("Cleaning up voice input resources...")
        voice_in.cleanup() # Ensure voice_in resources are released


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n\nGoodbye!")
    # Let the finally block within main() handle the primary cleanup