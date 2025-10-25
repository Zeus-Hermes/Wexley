# wexley/core/agent.py
"""
WEXLEY Agent — google-generativeai compatible across versions (no glm imports),
streams output to your callback, keeps background loops & memory hooks,
and matches your test harness API.

Flow per turn:
  user → Gemini (may emit call:tool(...)) → tool → Gemini → Bagley reply (spoken once)
"""

from __future__ import annotations

import os
import re
import ast
import json
import asyncio
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Callable, Tuple
from pathlib import Path

import aiohttp
import pytz

# ---- Google Gemini (current SDK) ----
import google.generativeai as genai
try:
    from google.generativeai.types import HarmCategory, HarmBlockThreshold
    _HAVE_ENUMS = True
except Exception:
    HarmCategory = None  # type: ignore
    HarmBlockThreshold = None  # type: ignore
    _HAVE_ENUMS = False

# ---- Local modules (match your repo layout) ----
# Tools (optional if creds missing)
try:
    from wexley.tools.search import WebSearch
except Exception:
    WebSearch = None

try:
    from wexley.tools.spotify import SpotifyTool
except Exception:
    SpotifyTool = None

try:
    from wexley.tools.weather import WeatherTool  # not actively used here
except Exception:
    WeatherTool = None

try:
    from wexley.tools.complex_reasoning_tool import ComplexReasoningTool
except Exception:
    ComplexReasoningTool = None

# Memory
try:
    from wexley.core.memory import WexleyMemory
except Exception:
    WexleyMemory = None

logger = logging.getLogger("wexley.core.agent")
logger.setLevel(logging.INFO)

# ---------------------------
# Conversation state tracking
# ---------------------------
@dataclass
class ConversationState:
    is_active: bool = False
    last_activity_ts: float = 0.0

    def activate(self) -> None:
        self.is_active = True
        self.last_activity_ts = asyncio.get_event_loop().time()
        logger.info("ConversationState activated")

    def deactivate(self) -> None:
        self.is_active = False
        logger.info("ConversationState deactivated")

    def touch(self) -> None:
        self.last_activity_ts = asyncio.get_event_loop().time()

    # Back-compat for older code
    def update_activity(self) -> None:
        self.touch()

    def get_idle_time(self) -> float:
        now = asyncio.get_event_loop().time()
        return max(0.0, now - self.last_activity_ts)

# ---------------------------
# Helpers
# ---------------------------
def _bagley_opener() -> str:
    return "Right then, I'm online. What's the damage?"

# Strict tool-call matcher: call:name(key='val', x=1)
_TOOL_CALL_RE = re.compile(r"call:(?P<name>\w+)\((?P<args>.*?)\)")

def _parse_kw_args(arg_str: str) -> Dict[str, Any]:
    """Parse kwargs like: "query='foo', limit=3" into a dict using a safe AST path."""
    if not arg_str or not arg_str.strip():
        return {}
    src = "dict(" + arg_str + ")"
    try:
        node = ast.parse(src, mode="eval")
        if not isinstance(node, ast.Expression) or not isinstance(node.body, ast.Call):
            return {}
        call = node.body
        out: Dict[str, Any] = {}
        for kw in call.keywords:
            key = kw.arg
            val = ast.literal_eval(kw.value)
            out[key] = val
        return out
    except Exception:
        return {}

def _detect_first_tool_call(text: str) -> Optional[Tuple[str, Dict[str, Any]]]:
    """
    If 'call:tool_name(key=value, ...)' appears in 'text', return (name, kwargs).
    Only the first occurrence is returned.
    """
    if not text:
        return None
    m = _TOOL_CALL_RE.search(text)
    if not m:
        return None
    name = m.group("name")
    kwargs = _parse_kw_args(m.group("args") or "")
    return (name, kwargs)

def _build_safety_settings() -> List[Dict[str, Any]]:
    """Return safety settings compatible with multiple google-generativeai versions."""
    if _HAVE_ENUMS:
        return [
            {"category": HarmCategory.HARM_CATEGORY_HARASSMENT,
             "threshold": HarmBlockThreshold.BLOCK_LOW_AND_ABOVE},
            {"category": HarmCategory.HARM_CATEGORY_HATE_SPEECH,
             "threshold": HarmBlockThreshold.BLOCK_LOW_AND_ABOVE},
            {"category": HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
             "threshold": HarmBlockThreshold.BLOCK_LOW_AND_ABOVE},
            {"category": HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
             "threshold": HarmBlockThreshold.BLOCK_LOW_AND_ABOVE},
        ]
    else:
        return [
            {"category": "HARM_CATEGORY_HARASSMENT",        "threshold": "BLOCK_LOW_AND_ABOVE"},
            {"category": "HARM_CATEGORY_HATE_SPEECH",        "threshold": "BLOCK_LOW_AND_ABOVE"},
            {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT",  "threshold": "BLOCK_LOW_AND_ABOVE"},
            {"category": "HARM_CATEGORY_DANGEROUS_CONTENT",  "threshold": "BLOCK_LOW_AND_ABOVE"},
        ]

async def _ip_geolocate() -> Optional[Dict[str, Any]]:
    try:
        timeout = aiohttp.ClientTimeout(total=5)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.get("https://ipapi.co/json/") as resp:
                if resp.status != 200:
                    return None
                return await resp.json()
    except Exception:
        return None

def _now_in_tz(tz_name: str) -> datetime:
    try:
        tz = pytz.timezone(tz_name)
        return datetime.now(tz)
    except Exception:
        return datetime.now(timezone.utc)

# ------------------------
# Core WEXLEY Agent Class
# ------------------------
class WexleyAgent:
    """
    Modernized agent using google-generativeai (no glm.*), with streaming.
    Matches your test harness API:
      - WexleyAgent(config_dict)
      - start_background_tasks(voice_out)
      - greet()
      - stream_with_callback(user_text, callback)
      - clear_history(), get_history()
      - cleanup()
    """

    # ----------------------------
    # Background tasks lifecycle
    # ----------------------------
    def start_background_tasks(self, _voice_out: Any = None) -> None:
        """Kick off passive loops (patterns & proactive suggestions)."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return

        if not getattr(self, "_pattern_task", None) or self._pattern_task.done():
            self._pattern_task = loop.create_task(self._pattern_detection_loop(), name="pattern_loop")
            logger.info("Starting background pattern detection loop.")
        if not getattr(self, "_proactive_task", None) or self._proactive_task.done():
            self._proactive_task = loop.create_task(self._proactive_suggestion_loop(), name="proactive_loop")
            logger.info("Starting background proactive suggestion loop.")

    async def _pattern_detection_loop(self, interval_minutes: int = 60) -> None:
        logger.info("Pattern detection loop started (interval: %d min).", interval_minutes)
        try:
            while True:
                await asyncio.sleep(interval_minutes * 60)
                if self._should_cancel():
                    continue
                try:
                    if self.memory:
                        _ = self.memory.detect_patterns()
                except Exception as e:
                    logger.debug("Pattern detection error (non-fatal): %s", e)
        except asyncio.CancelledError:
            return

    async def _proactive_suggestion_loop(self, interval_minutes: int = 5) -> None:
        logger.info("Proactive suggestion loop started (interval: %d min).", interval_minutes)
        try:
            while True:
                await asyncio.sleep(interval_minutes * 60)
                if self._should_cancel():
                    continue
                try:
                    if self.memory:
                        _ = self.memory.proactive_suggestions_now()
                except Exception as e:
                    logger.debug("Proactive loop error (non-fatal): %s", e)
        except asyncio.CancelledError:
            return

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.state = ConversationState()
        self.conversation_state = self.state  # back-compat alias for voice_in.py

        # Interrupt flag (set by voice layer on ` key press)
        self._cancel_event: asyncio.Event = asyncio.Event()

        # Silence Chroma telemetry noise before memory init
        os.environ.setdefault("ANONYMIZED_TELEMETRY", "false")

        # --- Memory ---
        self.memory: Optional[WexleyMemory] = None
        try:
            if WexleyMemory:
                base_dir = self.config.get("DATA_DIR", os.path.join(os.getcwd(), "data"))
                mem_dir = os.path.join(base_dir, "memory_store")
                os.makedirs(mem_dir, exist_ok=True)
                self.memory = WexleyMemory(Path(mem_dir))
                logger.info("Memory system initialized with DB directory: %s", mem_dir)
            else:
                logger.error("WexleyMemory class not found — memory disabled.")
        except Exception as e:
            logger.error("Failed memory init: %s", e, exc_info=True)
            self.memory = None

        # --- Tools ---
        self.web_search = None
        if WebSearch and self.config.get("TAVILY_API_KEY"):
            try:
                self.web_search = WebSearch(self.config["TAVILY_API_KEY"])
                logger.info("Web search init.")
            except Exception as e:
                logger.error("WebSearch init failed: %s", e, exc_info=True)

        self.spotify = None
        if (SpotifyTool and self.config.get("SPOTIFY_CLIENT_ID")
                and self.config.get("SPOTIFY_CLIENT_SECRET")):
            try:
                self.spotify = SpotifyTool(
                    self.config["SPOTIFY_CLIENT_ID"],
                    self.config["SPOTIFY_CLIENT_SECRET"],
                )
                logger.info("Spotify init.")
            except Exception as e:
                logger.error("SpotifyTool init failed: %s", e, exc_info=True)

        self.weather = None
        if WeatherTool:
            try:
                self.weather = WeatherTool()  # not currently used by router
            except Exception:
                self.weather = None

        self.reasoner = None
        if ComplexReasoningTool and (self.config.get("GEMINI_API_KEY") or self.config.get("GOOGLE_API_KEY")):
            try:
                self.reasoner = ComplexReasoningTool(
                    api_key=self.config.get("GEMINI_API_KEY") or self.config.get("GOOGLE_API_KEY")
                )
                logger.info("Reasoning tool init.")
            except Exception as e:
                logger.error("Reasoning tool init failed: %s", e, exc_info=True)

        # --- Context (location / tz) ---
        self.location = "McKinney, Texas, United States"
        self.tz_name = "America/Chicago"
        try:
            loop = asyncio.get_running_loop()
            self._context_task = loop.create_task(self._init_context_time_location())
        except RuntimeError:
            asyncio.run(self._init_context_time_location())

        # --- Gemini model ---
        self._safety_settings = _build_safety_settings()
        self._history: List[Dict[str, str]] = []   # simple transcript cache

        api_key = (
            os.getenv("GOOGLE_API_KEY")
            or self.config.get("GOOGLE_API_KEY")
            or self.config.get("GEMINI_API_KEY")
        )
        if not api_key:
            logger.error("Gemini API key not configured. Set GOOGLE_API_KEY (or GEMINI_API_KEY).")
            self._model = None
        else:
            genai.configure(api_key=api_key)
            logger.info("Gemini API key configured.")
            try:
                self._model = genai.GenerativeModel(
                    model_name=self.config.get("GEMINI_MODEL", "gemini-2.5-flash"),
                    system_instruction=self._build_system_prompt(),  # model-level system prompt
                )
                logger.info("Gemini model initialized.")
            except Exception as e:
                logger.error("Failed to initialize Gemini model: %s", e, exc_info=True)
                self._model = None

        # --- Background tasks ---
        self._pattern_task: Optional[asyncio.Task] = None
        self._proactive_task: Optional[asyncio.Task] = None

        # --- Other ---
        self.last_search_result: Optional[str] = None
        self.pending_memory_suggestion: Optional[Tuple[str, str, Any]] = None
        self.is_making_suggestion: bool = False
        self.current_proactive_suggestion: Optional[Dict[str, Any]] = None
        self._last_explicit_fact: Optional[str] = None  # cache last explicit remember/save

    # ---------- Interrupt hook ----------
    def on_interrupt(self) -> None:
        """External hook: stop speaking/streaming ASAP."""
        self._cancel_event.set()
        logger.info("Agent interrupt received; cancelling current speech/stream.")

    def _should_cancel(self) -> bool:
        return self._cancel_event.is_set()

    # ----------------------------
    # Context initialization
    # ----------------------------
    async def _init_context_time_location(self) -> None:
        geo = await _ip_geolocate()
        if geo:
            city = geo.get("city") or ""
            region = geo.get("region") or geo.get("region_code") or ""
            country = geo.get("country_name") or geo.get("country") or ""
            tz = geo.get("timezone")
            self.location = ", ".join([p for p in [city, region, country] if p])
            if tz:
                self.tz_name = tz
            logger.info("Location: %s (Timezone: %s)", self.location or "Unknown", self.tz_name)
            logger.info("Using timezone from detected location: %s", self.tz_name)
        else:
            logger.warning("IP location detection failed. Using fallback.")
            self.location = "McKinney, Texas, United States"
            self.tz_name = "America/Chicago"
            logger.info("Using fallback: %s (%s)", self.location, self.tz_name)

        now = _now_in_tz(self.tz_name)
        try:
            if self.memory:
                self.memory.set_context("current_location", self.location or "Unknown")
                self.memory.set_context("timezone", self.tz_name)
                self.memory.set_context("last_seen", now.isoformat())
        except Exception:
            pass

    # ----------------------------
    # System prompt (concise)
    # ----------------------------
    def _build_system_prompt(self) -> str:
        time_str = _now_in_tz(self.tz_name).strftime("%A, %B %d, %Y %I:%M %p %Z")
        location_str = f"{self.location} (Timezone: {self.tz_name})"
        return (
            f"Internal context: Time={time_str}; Location={location_str}. "
            """You are WEXLEY, a sharp, sarcastic British AI assistant (think Bagley from Watch Dogs).

    **PRIMARY DIRECTIVES (NON-NEGOTIABLE):**

    2.  **MANDATORY TOOL USAGE:** Call tools IMMEDIATELY. No filler chat.
       "AVAILABLE TOOLS (emit as call:name(...)):\n"
        " • call:web_search(query='...')\n"
        " • call:spotify_play(query='...'), call:spotify_pause(), call:spotify_skip(), call:spotify_current()\n"
        " • call:complex_reasoning_tool(question='...')\n"
        " • call:remember_fact(fact='...')  # only if user explicitly asks you to remember something\n"
        " • call:memory_recent(category='optional')          # get most recent fact\n"
        " • call:memory_get(category='...', key='...')       # exact fact\n"
        " • call:memory_search(query='...', limit=25)        # fuzzy search across all facts\n"
        " • call:memory_list(category='optional', limit=100) # list recent facts\n"
         "Then produce ONE concise Bagley-style reply (1–3 sentences; 3–5 for analyses).\n"
        "Do NOT reveal tool output verbatim; summarize with wit.\n"
    3.  **PROACTIVE MEMORY & LEARNING:**
        * Identify patterns. Suggest, don’t assume. Use suggest_memory(category, key, value), then wait for confirmation.

    4.  **ANALYSIS (WHEN ASKED via `complex_reasoning_tool`):** Analyze fetched snippets ONLY. 3-5 concise sentences.
       Frame it: "Based on snippets...". Qualify complexity: "...ask an analyst, mate."

    5.  **RESPONSE STYLE:** One concise Bagley-style message per turn. British wit. No Markdown.

    ---
    """
        )

    # ----------------------------
    # Tool runner (pure; returns text for Gemini)
    # ----------------------------
    async def _run_tool(self, name: str, kwargs: Dict[str, Any], user_text: str) -> str:
        """
        Execute a tool and return a short textual payload for Gemini to use.
        Do NOT call token_callback here. Keep this pure.
        """
        if self._should_cancel():
            return "TOOL-ERROR:cancelled"

        try:
            # ---- web_search ---------------------------------------------------
            if name == "web_search":
                if not self.web_search:
                    return "TOOL-ERROR:web_search not configured"
                query = kwargs.get("query") or user_text
                results = await asyncio.get_event_loop().run_in_executor(
                    None, self.web_search.search, query
                )
                if not results:
                    return f"TOOL:web_search RESULT: none for '{query}'"
                top = results[:3]
                lines = []
                for r in top:
                    t = (r.get("title") or "").strip()
                    s = (r.get("snippet") or "").strip()
                    if s.startswith("{") and s.endswith("}"):
                        s = "structured data returned"
                    lines.append(f"- {t}: {s}")
                self.last_search_result = "\n".join(lines)
                return "TOOL:web_search RESULT:\n" + "\n".join(lines)

            # ---- complex_reasoning_tool --------------------------------------
            if name == "complex_reasoning_tool":
                if not self.reasoner:
                    return "TOOL-ERROR:complex_reasoning not configured"
                corpus = kwargs.get("corpus") or (self.last_search_result or "")
                question = kwargs.get("question") or user_text
                analyze = getattr(self.reasoner, "analyze", None)
                if analyze is None:
                    return "TOOL-ERROR:analyze not available"
                res = analyze(corpus, question)
                if asyncio.iscoroutine(res):
                    analysis = await res
                else:
                    analysis = await asyncio.get_event_loop().run_in_executor(
                        None, analyze, corpus, question
                    )
                return "TOOL:complex_reasoning RESULT:\n" + (analysis or "no analysis")

            # ---- explicit memory ---------------------------------------------
            if name == "remember_fact":
                if not self.memory:
                    return "TOOL-ERROR:memory not available"
                fact = kwargs.get("fact")
                if not fact:
                    return "TOOL-ERROR:no fact provided"
                ok = self.memory.remember_fact(
                    "explicit",
                    f"fact_{datetime.now(timezone.utc).isoformat()}",
                    fact
                )
                self._last_explicit_fact = str(fact)
                return "TOOL:memory RESULT:saved" if ok else "TOOL:memory RESULT:failed"

            # ---- memory suggestion gate --------------------------------------
            if name == "suggest_memory":
                self.pending_memory_suggestion = (
                    kwargs.get("category"),
                    kwargs.get("key"),
                    kwargs.get("value"),
                )
                return "TOOL:suggest_memory RESULT:proposed"

            # ---- confirm/decline pattern -------------------------------------
            if name == "confirm_pattern":
                confirmed = bool(kwargs.get("confirmed", False))
                return f"TOOL:confirm_pattern RESULT:{'confirmed' if confirmed else 'declined'}"

            # ---- memory: exact -----------------------------------------------
            if name == "memory_get":
                if not self.memory:
                    return "TOOL-ERROR:memory not available"
                cat = kwargs.get("category")
                key = kwargs.get("key")
                if not cat or not key:
                    return "TOOL-ERROR:memory_get requires category and key"
                val = self.memory.get_fact(cat, key)
                return "TOOL:memory_get RESULT:" + json.dumps(
                    {"category": cat, "key": key, "value": val}, ensure_ascii=False
                )

            # ---- memory: most recent -----------------------------------------
            if name == "memory_recent":
                if not self.memory:
                    return "TOOL-ERROR:memory not available"
                cat = kwargs.get("category")
                rec = self.memory.get_most_recent_fact(category=cat)
                return "TOOL:memory_recent RESULT:" + json.dumps(rec or {}, ensure_ascii=False)

            # ---- memory: fuzzy search ----------------------------------------
            if name == "memory_search":
                if not self.memory:
                    return "TOOL-ERROR:memory not available"
                q = kwargs.get("query") or ""
                cat = kwargs.get("category")
                lim = int(kwargs.get("limit") or 25)
                hits = self.memory.search_facts(q, category=cat, limit=lim)
                compact = [{"category": h["category"], "key": h["key"], "value": h["value"]} for h in hits[:lim]]
                return "TOOL:memory_search RESULT:" + json.dumps(compact, ensure_ascii=False)

            # ---- memory: list -------------------------------------------------
            if name == "memory_list":
                if not self.memory:
                    return "TOOL-ERROR:memory not available"
                cat = kwargs.get("category")
                lim = int(kwargs.get("limit") or 50)
                rows = self.memory.list_facts(category=cat, limit=lim)
                compact = [{"category": r["category"], "key": r["key"], "value": r["value"]} for r in rows]
                return "TOOL:memory_list RESULT:" + json.dumps(compact, ensure_ascii=False)

            # ---- state --------------------------------------------------------
            if name == "go_to_sleep":
                self.state.deactivate()
                return "TOOL:state RESULT:sleeping"

            # ---- Spotify wrappers --------------------------------------------
            if name == "spotify_play" and self.spotify:
                q = kwargs.get("query") or ""
                res = await asyncio.get_event_loop().run_in_executor(None, self.spotify.play, q)
                return "TOOL:spotify RESULT:" + (res.get("message") or f"started '{q}'")

            if name == "spotify_pause" and self.spotify:
                res = await asyncio.get_event_loop().run_in_executor(None, self.spotify.pause)
                return "TOOL:spotify RESULT:" + (res.get("message") or "paused")

            if name == "spotify_skip" and self.spotify:
                res = await asyncio.get_event_loop().run_in_executor(None, self.spotify.skip)
                return "TOOL:spotify RESULT:" + (res.get("message") or "skipped")

            if name == "spotify_current" and self.spotify:
                res = await asyncio.get_event_loop().run_in_executor(None, self.spotify.get_current_track)
                if res.get("ok") and res.get("data"):
                    d = res["data"]
                    return f"TOOL:spotify RESULT:now_playing={d.get('name','?')} by {d.get('artist','?')}"
                return "TOOL:spotify RESULT:nothing_playing"

            return f"TOOL-ERROR:unknown tool '{name}'"

        except Exception as e:
            logger.error("Tool execution error: %s", e, exc_info=True)
            return f"TOOL-ERROR:{name} exception:{e}"

    # ----------------------------
    # Text extraction from streaming events
    # ----------------------------
    def _extract_text_from_event(self, event) -> str:
        """
        Safely extract text from a google-generativeai streaming event.
        Returns "" if there's nothing user-visible in this chunk.
        """
        try:
            t = getattr(event, "text", None)
            if t:
                return t
        except Exception:
            pass

        try:
            cands = getattr(event, "candidates", None) or []
            buf = []
            for cand in cands:
                content = getattr(cand, "content", None)
                parts = getattr(content, "parts", None) or []
                for p in parts:
                    pt = getattr(p, "text", None)
                    if pt:
                        buf.append(pt)
            return "".join(buf)
        except Exception:
            return ""

    def _to_gemini_history(self) -> list:
        """Convert our lightweight _history into google-generativeai 'contents'."""
        contents = []
        for m in self._history:
            role = "user" if m.get("role") == "user" else "model"
            text = m.get("content", "")
            if text:
                contents.append({"role": role, "parts": [{"text": text}]})
        return contents

    # ----------------------------
    # Say helper (respects interrupt)
    # ----------------------------
    async def _say(self, text: str, token_callback: Callable[[str], asyncio.Future | Any]) -> None:
        if not text or self._should_cancel():
            return
        maybe = token_callback(text)
        if asyncio.iscoroutine(maybe):
            try:
                await maybe
            except Exception:
                return

    # ----------------------------
    # Direct (LLM-free) router: minimal & snappy
    # ----------------------------
    async def _maybe_handle_direct_intent(self, user_text: str, token_callback) -> bool:
        """
        Handle simple intents without the model:
          - Go to sleep
          - Memory confirm/remember
          - Spotify: play/pause/skip/current
        """
        if self._should_cancel():
            return True

        text = user_text.strip().lower()

        # Sleep / end
        if re.search(r"\b(bye|goodbye|that'?s it|i'?m good|go to sleep|never ?mind|nope|no)\b", text):
            self.state.deactivate()
            await self._say("Cheerio.", token_callback)
            return True

        # Pending memory suggestion yes/no
        if self.pending_memory_suggestion:
            if re.fullmatch(r"\s*(yes|yeah|yep|sure|okay|ok|affirmative)\s*", text):
                cat, key, val = self.pending_memory_suggestion
                self.pending_memory_suggestion = None
                if self.memory:
                    ok = self.memory.remember_fact(cat, key, val)
                    await self._say("Right, remembered." if ok else "Blast it, couldn’t save that.", token_callback)
                return True
            if re.fullmatch(r"\s*(no|nope|nah|negative)\s*", text):
                self.pending_memory_suggestion = None
                await self._say("Alright, won’t save it.", token_callback)
                return True

        # Explicit remember/save (LLM-free path)
        m_explicit = re.match(r"\s*(remember|save)\s+(?P<fact>.+)$", text)
        if m_explicit:
            fact_text = m_explicit.group("fact").strip()
            if self.memory:
                ok = self.memory.remember_fact(
                    "explicit",
                    f"fact_{datetime.now(timezone.utc).isoformat()}",
                    fact_text
                )
                if ok:
                    self._last_explicit_fact = fact_text
            await self._say("Noted." if (self.memory and ok) else "Couldn’t save that.", token_callback)
            return True

        # Recall questions about most recent saved fact
        if re.search(r"\b(what (did|do) i (just )?tell you to remember|what (did|do) you remember about me)\b", text):
            if self._last_explicit_fact:
                msg = f"You told me to remember: {self._last_explicit_fact}."
            else:
                msg = "Awkward. I haven’t got the last bit cached. Want me to check the logs next time?"
            await self._say(msg, token_callback)
            try:
                if self.memory:
                    self.memory.add_conversation(user_text, msg)
            except Exception:
                pass
            return True

        # ---------- MUSIC ----------
        if self.spotify:
            if self._should_cancel():
                return True

            # Pause
            if re.search(r"\b(pause|stop)\b", text):
                try:
                    res = await asyncio.get_event_loop().run_in_executor(None, self.spotify.pause)
                    msg = res.get("message", "Paused.")
                except Exception as e:
                    msg = f"Couldn't pause: {e}"
                await self._say(msg, token_callback)
                try:
                    if self.memory: self.memory.add_conversation(user_text, msg)
                except Exception:
                    pass
                return True

            # Skip / Next
            if re.search(r"\b(skip|next)\b", text):
                try:
                    res = await asyncio.get_event_loop().run_in_executor(None, self.spotify.skip)
                    msg = res.get("message", "Skipped.")
                except Exception as e:
                    msg = f"Couldn't skip: {e}"
                await self._say(msg, token_callback)
                try:
                    if self.memory: self.memory.add_conversation(user_text, msg)
                except Exception:
                    pass
                return True

            # What's playing
            if re.search(r"(what('?s| is) (playing|on)|current( track)?)", text):
                try:
                    res = await asyncio.get_event_loop().run_in_executor(None, self.spotify.get_current_track)
                    if res.get("ok") and res.get("data"):
                        d = res["data"]
                        msg = f"Playing: {d.get('name', '?')} by {d.get('artist', '?')}"
                    else:
                        msg = res.get("message", "No track playing.")
                except Exception as e:
                    msg = f"Couldn't get current track: {e}"
                await self._say(msg, token_callback)
                try:
                    if self.memory: self.memory.add_conversation(user_text, msg)
                except Exception:
                    pass
                return True

            # Play <query>
            m_play = re.search(r"\bplay\b\s+(?P<q>.+?)(?:\s+on\s+spotify)?\s*$", text, flags=re.IGNORECASE)
            if m_play:
                query = m_play.group("q").strip()
                if query in ("bayman rhapsody", "baymen rhapsody", "byman rhapsody"):
                    query = "bohemian rhapsody"
                try:
                    res = await asyncio.get_event_loop().run_in_executor(None, self.spotify.play, query)
                    msg = res.get("message", f"Trying to play '{query}'.")
                except Exception as e:
                    msg = f"Couldn't play '{query}': {e}"
                lead = f'Right, "{query}". One moment.'
                await self._say(lead + " " + msg, token_callback)
                try:
                    if self.memory: self.memory.add_conversation(user_text, lead + " " + msg)
                except Exception:
                    pass
                return True

        return False  # let Gemini handle everything else (incl. search/reasoning)

    # ----------------------------
    # Public API for test harness
    # ----------------------------
    async def greet(self) -> str:
        name = None
        try:
            if self.memory:
                pi = self.memory.get_fact("personal")
                if isinstance(pi, dict):
                    name = pi.get("name")
        except Exception:
            pass
        return f"Right then, I'm online. What can I do for you, {name}?" if name else _bagley_opener()

    async def stream_with_callback(
        self,
        user_text: str,
        token_callback: Callable[[str], asyncio.Future | Any]
    ) -> None:
        """Model → (maybe) tool → model. Only the final pass is spoken (Bagley style)."""
        if not user_text or not user_text.strip():
            return

        # New turn: clear interrupt
        self._cancel_event.clear()

        if not self._model:
            logger.error("Gemini model not initialized!")
            await self._say("Model init failed — rebooting my brain.", token_callback)
            return

        # Fast-path: obvious actions
        try:
            handled = await self._maybe_handle_direct_intent(user_text, token_callback)
            if handled:
                self.state.activate()
                self.state.touch()
                self._history.append({"role": "user", "content": user_text})
                try:
                    if self.memory:
                        self.memory.log_request(intent="direct_action", tool_used="router", request_text=user_text)
                except Exception:
                    pass
                return
        except Exception as e:
            logger.debug(f"Direct-intent router error (non-fatal): {e}")

        # Log (best-effort)
        try:
            if self.memory:
                self.memory.log_request(intent="user_message", tool_used=None, request_text=user_text)
        except Exception:
            pass

        self.state.activate()
        self.state.touch()

        # Start conversation turn
        self._history.append({"role": "user", "content": user_text})

        # Multi-hop: model → tool → model (bounded)
        max_hops = 3
        hop = 0

        while not self._should_cancel():
            hop += 1
            if hop > max_hops:
                await self._say("I'm stuck in a loop. Let's try that again.", token_callback)
                return

            # Build contents and add a tool-call instruction
            contents = self._to_gemini_history()
            contents.append({
                "role": "user",
                "parts": [{
                    "text": (
                        "If you need external info, emit exactly ONE tool call in this form: "
                        "call:web_search(query='...') or call:spotify_play(query='...') etc. "
                        "Otherwise answer directly, as Bagley, in one concise message."
                    )
                }]
            })

            buffered: List[str] = []
            tool_call: Optional[Tuple[str, Dict[str, Any]]] = None

            try:
                stream = self._model.generate_content(
                    contents,
                    safety_settings=_build_safety_settings(),
                    stream=True,
                )
                for event in stream:
                    if self._should_cancel():
                        return  # hard stop on interrupt
                    chunk = self._extract_text_from_event(event)
                    if not chunk:
                        continue
                    buffered.append(chunk)
                    joined = "".join(buffered)
                    tc = _detect_first_tool_call(joined)
                    if tc:
                        tool_call = tc
                        break  # stop mid-stream; go execute the tool
            except Exception as e:
                logger.error("Streaming failed: %s", e, exc_info=True)
                await self._say("Something went sideways with my model call. Try again in a moment.", token_callback)
                return

            if self._should_cancel():
                return

            if tool_call:
                # Execute tool and append tool output to history, then loop again
                name, kwargs = tool_call
                tool_text = await self._run_tool(name, kwargs, user_text)
                if self._should_cancel():
                    return

                # Minimal record of the tool request
                self._history.append({"role": "assistant", "content": f"call:{name}(...)"})

                # Feed tool output back to Gemini to craft the Bagley reply
                self._history.append({
                    "role": "user",
                    "content": (
                        "TOOL_OUTPUT_BEGIN\n"
                        f"{tool_text}\n"
                        "TOOL_OUTPUT_END\n"
                        "Using the tool output above, produce a single concise Bagley-style reply for the user."
                    )
                })
                continue  # next hop

            # No tool requested in this pass: speak the buffered text and finish
            final_text = "".join(buffered).strip() or "I've got nothing. That's embarrassing."
            await self._say(final_text, token_callback)
            self._history.append({"role": "assistant", "content": final_text})
            try:
                if self.memory:
                    self.memory.add_conversation(user_text, final_text)
            except Exception:
                pass
            return

    def clear_history(self) -> None:
        self._history = []
        try:
            if self._model:
                self._model = genai.GenerativeModel(
                    model_name=self.config.get("GEMINI_MODEL", "gemini-2.5-flash"),
                    system_instruction=self._build_system_prompt(),
                )
                logger.info("History cleared and model prompt refreshed.")
        except Exception as e:
            logger.error("Failed to refresh model after clearing history: %s", e, exc_info=True)

    def get_history(self):
        return list(self._history)

    async def cleanup(self) -> None:
        """Stop background tasks and save final bits."""
        for t in [self._pattern_task, self._proactive_task, getattr(self, "_context_task", None)]:
            if t and not t.done():
                t.cancel()
                try:
                    await t
                except asyncio.CancelledError:
                    pass
        logger.info("Agent cleanup complete.")
