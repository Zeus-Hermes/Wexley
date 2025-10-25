

"""
WEXLEY Agent Loop
Orchestrates reasoning, tool selection, and response generation.
"""

import asyncio
import logging
from typing import Dict, Any, Optional, List
from openai import AsyncOpenAI

from .prompts import SYSTEM_PROMPT

logger = logging.getLogger(__name__)


class WexleyAgent:
    """Main agent orchestrator for WEXLEY."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.tools = {}

        # Initialize OpenAI client
        self.client = AsyncOpenAI(api_key=config.get("OPENAI_API_KEY"))
        self.model = config.get("CHAT_MODEL", "gpt-4o-mini")
        self.temperature = config.get("TEMPERATURE", 0.3)
        self.max_tokens = config.get("MAX_TOKENS", 2000)

        # Conversation history
        self.conversation_history: List[Dict[str, str]] = []

        # Initialize memory system
        from pathlib import Path
        from .memory import WexleyMemory
        data_dir = config.get("DATA_DIR", Path.home() / ".wexley" / "data")
        self.memory = WexleyMemory(data_dir)

        # Initialize web search
        from ..tools.search import WebSearch
        tavily_key = config.get("TAVILY_API_KEY")
        if not tavily_key:
            logger.warning("No TAVILY_API_KEY found - web search disabled")
            self.web_search = None
        else:
            self.web_search = WebSearch(tavily_key)

        # Initialize Spotify
        from ..tools.spotify import SpotifyTool
        spotify_client_id = config.get("SPOTIFY_CLIENT_ID")
        spotify_client_secret = config.get("SPOTIFY_CLIENT_SECRET")

        if not spotify_client_id or not spotify_client_secret:
            logger.warning("No Spotify credentials found - music control disabled")
            self.spotify = None
        else:
            self.spotify = SpotifyTool(spotify_client_id, spotify_client_secret)

        # Define function calling tools for OpenAI
        self.function_definitions = [
            {
                "type": "function",
                "function": {
                    "name": "web_search",
                    "description": "Search the web for current information, news, facts, or anything you don't know. Use this when the user asks about recent events, current prices, news, or anything that requires up-to-date information.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "The search query to look up"
                            }
                        },
                        "required": ["query"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "remember_fact",
                    "description": "Store a fact or preference about the user that they explicitly asked you to remember. Use this when the user says things like 'remember that...', 'don't forget...', etc.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "memory": {
                                "type": "string",
                                "description": "The fact or preference to remember"
                            }
                        },
                        "required": ["memory"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "spotify_play",
                    "description": "Play music on Spotify. Can search for and play songs, artists, or albums.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "Song name, artist, or album to play"
                            }
                        },
                        "required": ["query"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "spotify_pause",
                    "description": "Pause Spotify playback.",
                    "parameters": {
                        "type": "object",
                        "properties": {}
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "spotify_skip",
                    "description": "Skip to the next track on Spotify.",
                    "parameters": {
                        "type": "object",
                        "properties": {}
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "spotify_current",
                    "description": "Get information about the currently playing track on Spotify.",
                    "parameters": {
                        "type": "object",
                        "properties": {}
                    }
                }
            }
        ]

        logger.info(f"WEXLEY agent initialized with model: {self.model}")

    def _init_spotify(self):
        """Initialize Spotify on first use (lazy initialization)."""
        if self.spotify is None and self.spotify_client_id and self.spotify_client_secret:
            from ..tools.spotify import SpotifyTool
            self.spotify = SpotifyTool(self.spotify_client_id, self.spotify_client_secret)
            logger.info("Spotify initialized")

    async def process(self, user_input: str, streaming: bool = True) -> str:
        """
        Process user input and generate response.

        Args:
            user_input: The user's voice input (transcribed)
            streaming: If True, stream the response token by token

        Returns:
            Response text to be spoken
        """
        logger.info(f"Processing input: {user_input[:50]}...")

        # Add user message to history
        self.conversation_history.append({
            "role": "user",
            "content": user_input
        })

        # Build messages for OpenAI
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            *self.conversation_history
        ]

        try:
            if streaming:
                response = await self._stream_response(messages)
            else:
                response = await self._generate_response(messages)

            # Add assistant response to history
            self.conversation_history.append({
                "role": "assistant",
                "content": response
            })

            logger.info(f"Generated response: {response[:50]}...")
            return response

        except Exception as e:
            logger.error(f"Error processing request: {e}")
            return "Sorry, I encountered an error processing that. Could you try again?"

    async def _generate_response(self, messages: List[Dict[str, str]]) -> str:
        """Generate a complete response (non-streaming)."""
        response = await self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens
        )
        return response.choices[0].message.content

    async def _stream_response(self, messages: List[Dict[str, str]]) -> str:
        """Generate a streaming response (for voice output)."""
        full_response = ""
        stream = await self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            stream=True
        )

        async for chunk in stream:
            if chunk.choices[0].delta.content:
                content = chunk.choices[0].delta.content
                full_response += content
                # Print to console for visual feedback
                print(content, end="", flush=True)

        print()  # New line after streaming
        return full_response

    async def stream_with_callback(self, user_input: str, callback):
        """
        Stream response and call callback with sentence chunks for immediate TTS.

        Args:
            user_input: The user's message
            callback: Async function to call with each sentence chunk
        """
        logger.info(f"Processing input with streaming callback: {user_input[:50]}...")

        # Add user message to history
        self.conversation_history.append({
            "role": "user",
            "content": user_input
        })

        # Get relevant memory context
        memory_context = self.memory.get_relevant_context(user_input)

        # Build system prompt with memory
        system_content = SYSTEM_PROMPT
        if memory_context:
            system_content += f"\n\n<memory>\nRelevant context from past conversations:\n{memory_context}\n</memory>"

        # Build messages for OpenAI
        messages = [
            {"role": "system", "content": system_content},
            *self.conversation_history
        ]

        try:
            # First, check if we need to use tools (non-streaming)
            initial_response = await self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                tools=self.function_definitions,
                tool_choice="auto"
            )

            response_message = initial_response.choices[0].message

            # Check if GPT wants to call a function
            if response_message.tool_calls:
                # Process tool calls
                tool_call = response_message.tool_calls[0]
                function_name = tool_call.function.name

                if function_name == "web_search":
                    # Check if web search is available
                    if not self.web_search:
                        error_msg = "Web search isn't set up yet. Need a Tavily API key in your .env file."
                        await callback(error_msg)
                        print()

                        self.conversation_history.append({
                            "role": "assistant",
                            "content": error_msg
                        })

                        return error_msg

                    import json
                    args = json.loads(tool_call.function.arguments)
                    query = args.get("query", "")

                    # Let user know we're searching
                    search_msg = f"Right, looking that up for you..."
                    await callback(search_msg)
                    print(f"\n🔍 Searching: {query}\n")

                    # Perform search
                    results = self.web_search.search(query, max_results=3)

                    if not results:
                        # Search failed or no results
                        error_response = "Couldn't find anything useful. DuckDuckGo's being a pain. Want me to try a different way?"
                        await callback(error_response)
                        print()

                        self.conversation_history.append({
                            "role": "assistant",
                            "content": error_response
                        })

                        return error_response

                    # Format results for GPT
                    search_summary = f"Web search results for '{query}':\n\n"
                    for i, result in enumerate(results, 1):
                        search_summary += f"{i}. {result['title']}\n{result['snippet']}\n\n"

                    # Add function result to messages
                    messages.append({
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [tool_call.model_dump()]
                    })
                    messages.append({
                        "role": "tool",
                        "content": search_summary,
                        "tool_call_id": tool_call.id
                    })

                    # Now stream the final response with search results
                    full_response = ""
                    sentence_buffer = ""

                    stream = await self.client.chat.completions.create(
                        model=self.model,
                        messages=messages,
                        temperature=self.temperature,
                        max_tokens=self.max_tokens,
                        stream=True
                    )

                    async for chunk in stream:
                        if chunk.choices[0].delta.content:
                            content = chunk.choices[0].delta.content
                            full_response += content
                            sentence_buffer += content

                            # Print to console
                            print(content, end="", flush=True)

                            # Check if we have a complete sentence
                            if any(punct in sentence_buffer for punct in ['. ', '! ', '? ', '\n\n']):
                                # Find the last sentence-ending punctuation
                                for punct in ['. ', '! ', '? ']:
                                    if punct in sentence_buffer:
                                        idx = sentence_buffer.rfind(punct)
                                        if idx != -1:
                                            # Extract complete sentence(s)
                                            complete = sentence_buffer[:idx + 1].strip()
                                            if complete:
                                                # Send to voice output
                                                await callback(complete)
                                            # Keep remainder in buffer
                                            sentence_buffer = sentence_buffer[idx + 2:]
                                            break

                    # Send any remaining text
                    if sentence_buffer.strip():
                        await callback(sentence_buffer.strip())

                    print()

                    # Add to history
                    self.conversation_history.append({
                        "role": "assistant",
                        "content": full_response
                    })

                    return full_response

                # Handle remember_fact function
                elif function_name == "remember_fact":
                    import json
                    args = json.loads(tool_call.function.arguments)
                    memory = args.get("memory", "")

                    # Store in memory
                    self.memory.add_explicit_memory(memory)

                    response_text = f"Right, noted. {memory}"
                    await callback(response_text)
                    print(f"\n💾 Stored: {memory}\n")

                    self.conversation_history.append({"role": "assistant", "content": response_text})
                    return response_text

                # Handle Spotify functions
                elif function_name == "spotify_play":
                    if not self.spotify:
                        error_msg = "Spotify isn't set up yet. Need credentials in your .env file."
                        await callback(error_msg)
                        self.conversation_history.append({"role": "assistant", "content": error_msg})
                        return error_msg

                    import json
                    args = json.loads(tool_call.function.arguments)
                    query = args.get("query", "")

                    result = self.spotify.play(query)
                    response_text = result["message"] if result["ok"] else f"Couldn't do that. {result['message']}"

                    await callback(response_text)
                    print(f"\n{response_text}\n")
                    self.conversation_history.append({"role": "assistant", "content": response_text})
                    return response_text

                elif function_name == "spotify_pause":
                    if not self.spotify:
                        error_msg = "Spotify isn't set up."
                        await callback(error_msg)
                        self.conversation_history.append({"role": "assistant", "content": error_msg})
                        return error_msg

                    result = self.spotify.pause()
                    response_text = "Paused." if result["ok"] else "Couldn't pause."

                    await callback(response_text)
                    print(f"\n{response_text}\n")
                    self.conversation_history.append({"role": "assistant", "content": response_text})
                    return response_text

                elif function_name == "spotify_skip":
                    if not self.spotify:
                        error_msg = "Spotify isn't set up."
                        await callback(error_msg)
                        self.conversation_history.append({"role": "assistant", "content": error_msg})
                        return error_msg

                    result = self.spotify.skip()
                    response_text = "Skipped." if result["ok"] else "Couldn't skip."

                    await callback(response_text)
                    print(f"\n{response_text}\n")
                    self.conversation_history.append({"role": "assistant", "content": response_text})
                    return response_text

                elif function_name == "spotify_current":
                    if not self.spotify:
                        error_msg = "Spotify isn't set up."
                        await callback(error_msg)
                        self.conversation_history.append({"role": "assistant", "content": error_msg})
                        return error_msg

                    result = self.spotify.get_current_track()

                    if result["ok"]:
                        data = result["data"]
                        response_text = f"{data['name']} by {data['artist']}."
                    else:
                        response_text = "Nothing's playing."

                    await callback(response_text)
                    print(f"\n{response_text}\n")
                    self.conversation_history.append({"role": "assistant", "content": response_text})
                    return response_text

            # No tool calls - just stream the regular response
            else:
                full_response = response_message.content or ""

                # Stream it sentence by sentence for voice
                sentences = full_response.replace('! ', '!|').replace('? ', '?|').replace('. ', '.|').split('|')

                for sentence in sentences:
                    if sentence.strip():
                        print(sentence, end="", flush=True)
                        await callback(sentence.strip())

                print()

                # Add to history
                self.conversation_history.append({
                    "role": "assistant",
                    "content": full_response
                })

                # Store in memory
                self.memory.add_conversation(user_input, full_response)

                logger.info(f"Generated response: {full_response[:50]}...")
                return full_response

        except Exception as e:
            logger.error(f"Error processing request: {e}", exc_info=True)
            error_msg = "Bloody hell, something went wrong. Try again?"
            await callback(error_msg)
            return error_msg

    def clear_history(self):
        """Clear conversation history."""
        self.conversation_history = []
        logger.info("Conversation history cleared")

    def get_history(self) -> List[Dict[str, str]]:
        """Get current conversation history."""
        return self.conversation_history.copy()

    def register_tool(self, name: str, tool: Any):
        """Register a tool for the agent to use."""
        self.tools[name] = tool
        logger.info(f"Registered tool: {name}")