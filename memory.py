# wexley/core/memory.py
"""
Memory system for WEXLEY using SQLite for structured data and ChromaDB for conversations.
Handles explicit facts, learned defaults, request logging, PATTERN DETECTION, and pattern storage.
"""

from __future__ import annotations

import os
import json
import csv
import sqlite3
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime, timezone, timedelta

import chromadb
from chromadb.config import Settings

# Configure ChromaDB telemetry disabling
os.environ["ANONYMIZED_TELEMETRY"] = "False"

logger = logging.getLogger(__name__)

# --- Constants ---
CONFIRMATION_THRESHOLD = 3            # For learned defaults
PATTERN_DETECTION_THRESHOLD = 3       # How many times an action must occur in context to become a pattern
PATTERN_RECENCY_DAYS = 30             # How far back to look for patterns


class WexleyMemory:
    """Hybrid memory: SQLite for structured data, ChromaDB for semantic history."""

    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.db_file = self.db_path / "wexley_memory.db"
        self.conn: Optional[sqlite3.Connection] = None
        self._connect_db()
        self._create_tables()

        # --- ChromaDB setup (semantic convos) ---
        try:
            self.chroma_client = chromadb.PersistentClient(
                path=str(self.db_path / "chroma"),
                settings=Settings(anonymized_telemetry=False, allow_reset=True),
            )
            self.conversation_collection = self.chroma_client.get_or_create_collection(
                name="conversations",
                metadata={"hnsw:space": "cosine"},
            )
            logger.info("ChromaDB connection established.")
        except Exception as e:
            logger.error(f"Failed to initialize ChromaDB: {e}", exc_info=True)
            self.chroma_client = None
            self.conversation_collection = None

        logger.info(f"Memory system initialized with SQLite DB at {self.db_file}")

    # -----------------------------
    # SQLite setup / lifecycle
    # -----------------------------
    def _connect_db(self):
        """Establish SQLite connection."""
        try:
            self.db_path.mkdir(parents=True, exist_ok=True)
            # check_same_thread=False so we can use run_in_executor safely;
            # WAL improves concurrency.
            self.conn = sqlite3.connect(
                self.db_file,
                detect_types=sqlite3.PARSE_DECLTYPES | sqlite3.PARSE_COLNAMES,
                check_same_thread=False,
            )
            self.conn.row_factory = sqlite3.Row
            self.conn.execute("PRAGMA journal_mode=WAL;")
            self.conn.execute("PRAGMA foreign_keys=ON;")
            logger.info(f"Connected to SQLite database: {self.db_file}")
        except sqlite3.Error as e:
            logger.error(f"Error connecting to SQLite database: {e}", exc_info=True)
            self.conn = None

    def _create_tables(self):
        """Create necessary SQLite tables if they don't exist."""
        if not self.conn:
            logger.error("No DB connection for table creation.")
            return

        sql_commands = [
            # Facts the user or agent explicitly stores (key is unique per category)
            """
            CREATE TABLE IF NOT EXISTS user_facts (
                fact_id INTEGER PRIMARY KEY AUTOINCREMENT,
                category TEXT NOT NULL,
                key      TEXT NOT NULL,
                value    TEXT NOT NULL,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(category, key)
            );
            """,
            # Learned defaults for choosing tools / strategies
            """
            CREATE TABLE IF NOT EXISTS learned_defaults (
                intent TEXT PRIMARY KEY NOT NULL,
                preferred_tool TEXT NOT NULL,
                confirmation_count INTEGER DEFAULT 0,
                last_confirmed TIMESTAMP,
                is_default BOOLEAN DEFAULT FALSE
            );
            """,
            # Request logs (for pattern detection)
            """
            CREATE TABLE IF NOT EXISTS request_logs (
                log_id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                intent TEXT,
                tool_used TEXT,
                request_text TEXT,
                context_time TEXT,
                context_location TEXT
            );
            """,
            "CREATE INDEX IF NOT EXISTS idx_request_logs_intent_time ON request_logs(intent, context_time);",
            # Recognized patterns (potential or confirmed routines)
            """
            CREATE TABLE IF NOT EXISTS recognized_patterns (
                pattern_id INTEGER PRIMARY KEY AUTOINCREMENT,
                intent TEXT NOT NULL,
                trigger_context TEXT NOT NULL,
                action_details TEXT,
                suggestion_count INTEGER DEFAULT 0,
                is_confirmed BOOLEAN DEFAULT FALSE,
                last_triggered TIMESTAMP,
                UNIQUE(intent, trigger_context)
            );
            """,
        ]
        try:
            cur = self.conn.cursor()
            for cmd in sql_commands:
                cur.execute(cmd)
            self.conn.commit()
            logger.info("Database tables ensured.")
        except sqlite3.Error as e:
            logger.error(f"Error creating SQLite tables: {e}", exc_info=True)

    def close_db(self):
        """Close the SQLite connection."""
        if self.conn:
            try:
                self.conn.close()
            finally:
                logger.info("SQLite closed.")
                self.conn = None

    def __del__(self):
        self.close_db()

    # -----------------------------
    # Helpers
    # -----------------------------
    @staticmethod
    def _jsonish(value_str: str) -> bool:
        return (
            isinstance(value_str, str)
            and len(value_str) >= 2
            and (
                (value_str[0] == "{" and value_str[-1] == "}")
                or (value_str[0] == "[" and value_str[-1] == "]")
            )
        )

    def _parse_value(self, value_str: str) -> Any:
        """Helper to parse JSON if present, otherwise return raw string."""
        try:
            if self._jsonish(value_str):
                return json.loads(value_str)
        except Exception:
            pass
        return value_str

    # -----------------------------
    # Facts (write)
    # -----------------------------
    def remember_fact(self, category: str, key: str, value: Any) -> bool:
        """Upsert a fact (category/key). Value stored as JSON if dict/list."""
        if not self.conn:
            return False
        value_str = value if isinstance(value, str) else json.dumps(value)
        sql = """
        INSERT INTO user_facts (category, key, value, timestamp)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(category, key) DO UPDATE SET
            value=excluded.value,
            timestamp=excluded.timestamp;
        """
        try:
            cur = self.conn.cursor()
            cur.execute(sql, (category, key, value_str, datetime.now(timezone.utc)))
            self.conn.commit()
            logger.info(f"Remembered: {category}.{key}")
            return True
        except sqlite3.Error as e:
            logger.error(f"Error remembering {category}.{key}: {e}", exc_info=True)
            return False

    def add_explicit_memory(self, memory: str) -> bool:
        """Store a free-form explicit memory under a timestamped key."""
        key = f"explicit_{datetime.now(timezone.utc).isoformat()}"
        return self.remember_fact("explicit_memory", key, memory)

    def forget_fact(self, category: str, key: str) -> bool:
        """Delete a single fact by exact category/key."""
        if not self.conn:
            return False
        sql = "DELETE FROM user_facts WHERE category = ? AND key = ?"
        try:
            cur = self.conn.cursor()
            cur.execute(sql, (category, key))
            self.conn.commit()
            ok = cur.rowcount > 0
            logger.info(f"Forget {category}.{key}: {'Success' if ok else 'Not Found'}")
            return ok
        except sqlite3.Error as e:
            logger.error(f"Error forgetting {category}.{key}: {e}", exc_info=True)
            return False

    def forget_like(self, needle: str, category: Optional[str] = None) -> int:
        """
        Delete facts whose key or value contains 'needle' (case-insensitive).
        Returns number of deleted rows.
        """
        if not self.conn:
            return 0
        try:
            cur = self.conn.cursor()
            q = f"%{needle}%"
            if category:
                cur.execute(
                    """
                    DELETE FROM user_facts
                    WHERE category = ?
                      AND (LOWER(key) LIKE LOWER(?) OR LOWER(value) LIKE LOWER(?))
                    """,
                    (category, q, q),
                )
            else:
                cur.execute(
                    """
                    DELETE FROM user_facts
                    WHERE (LOWER(key) LIKE LOWER(?) OR LOWER(value) LIKE LOWER(?))
                    """,
                    (q, q),
                )
            self.conn.commit()
            deleted = cur.rowcount or 0
            logger.info(f"forget_like('{needle}', category={category}) -> {deleted} row(s)")
            return deleted
        except sqlite3.Error as e:
            logger.error(f"Error in forget_like: {e}", exc_info=True)
            return 0

    # -----------------------------
    # Facts (read / recall)
    # -----------------------------
    def get_fact(self, category: str, key: Optional[str] = None) -> Any:
        """Get a single fact by category/key, or dict of all key→value by category."""
        if not self.conn:
            return None
        try:
            cur = self.conn.cursor()
            if key:
                cur.execute(
                    "SELECT value FROM user_facts WHERE category = ? AND key = ?",
                    (category, key),
                )
                row = cur.fetchone()
                return self._parse_value(row["value"]) if row else None
            # All facts in category
            cur.execute(
                "SELECT key, value FROM user_facts WHERE category = ? ORDER BY timestamp DESC",
                (category,),
            )
            rows = cur.fetchall()
            return {r["key"]: self._parse_value(r["value"]) for r in rows} if rows else None
        except sqlite3.Error as e:
            logger.error(f"Error getting {category}.{key}: {e}", exc_info=True)
            return None

    def list_facts(self, category: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
        """
        Return recent facts (optionally filtered by category).
        Each item: {"category","key","value","timestamp"} ordered by timestamp desc.
        """
        if not self.conn:
            return []
        try:
            cur = self.conn.cursor()
            if category:
                cur.execute(
                    """
                    SELECT category, key, value, timestamp
                    FROM user_facts
                    WHERE category=?
                    ORDER BY timestamp DESC
                    LIMIT ?
                    """,
                    (category, limit),
                )
            else:
                cur.execute(
                    """
                    SELECT category, key, value, timestamp
                    FROM user_facts
                    ORDER BY timestamp DESC
                    LIMIT ?
                    """,
                    (limit,),
                )
            rows = cur.fetchall()
            return [
                {
                    "category": r["category"],
                    "key": r["key"],
                    "value": self._parse_value(r["value"]),
                    "timestamp": r["timestamp"],
                }
                for r in rows
            ]
        except sqlite3.Error as e:
            logger.error(f"Error listing facts: {e}", exc_info=True)
            return []

    def get_most_recent_fact(self, category: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """Return the most recent fact (optionally filtered by category)."""
        if not self.conn:
            return None
        try:
            cur = self.conn.cursor()
            if category:
                cur.execute(
                    """
                    SELECT category, key, value, timestamp
                    FROM user_facts
                    WHERE category=?
                    ORDER BY timestamp DESC
                    LIMIT 1
                    """,
                    (category,),
                )
            else:
                cur.execute(
                    """
                    SELECT category, key, value, timestamp
                    FROM user_facts
                    ORDER BY timestamp DESC
                    LIMIT 1
                    """
                )
            row = cur.fetchone()
            if not row:
                return None
            return {
                "category": row["category"],
                "key": row["key"],
                "value": self._parse_value(row["value"]),
                "timestamp": row["timestamp"],
            }
        except sqlite3.Error as e:
            logger.error(f"Error getting most recent fact: {e}", exc_info=True)
            return None

    def search_facts(self, query: str, category: Optional[str] = None, limit: int = 50) -> List[Dict[str, Any]]:
        """
        LIKE-based search over key and value (case-insensitive).
        Each item: {"category","key","value","timestamp"}.
        """
        if not self.conn:
            return []
        try:
            cur = self.conn.cursor()
            q = f"%{query}%"
            if category:
                cur.execute(
                    """
                    SELECT category, key, value, timestamp
                    FROM user_facts
                    WHERE category=?
                      AND (LOWER(key) LIKE LOWER(?) OR LOWER(value) LIKE LOWER(?))
                    ORDER BY timestamp DESC
                    LIMIT ?
                    """,
                    (category, q, q, limit),
                )
            else:
                cur.execute(
                    """
                    SELECT category, key, value, timestamp
                    FROM user_facts
                    WHERE (LOWER(key) LIKE LOWER(?) OR LOWER(value) LIKE LOWER(?))
                    ORDER BY timestamp DESC
                    LIMIT ?
                    """,
                    (q, q, limit),
                )
            rows = cur.fetchall()
            return [
                {
                    "category": r["category"],
                    "key": r["key"],
                    "value": self._parse_value(r["value"]),
                    "timestamp": r["timestamp"],
                }
                for r in rows
            ]
        except sqlite3.Error as e:
            logger.error(f"Error searching facts: {e}", exc_info=True)
            return []

    def get_all_explicit_memories(self) -> List[Dict[str, Any]]:
        """Convenience: list of explicit memories saved in 'explicit_memory' category."""
        facts = self.get_fact("explicit_memory")
        if not isinstance(facts, dict):
            return []
        return [{"id": k, "content": v} for k, v in facts.items()]

    def export_facts_csv(self, out_path: Path) -> int:
        """Export all facts to a CSV. Returns number of rows written."""
        if not self.conn:
            return 0
        try:
            cur = self.conn.cursor()
            cur.execute(
                "SELECT category, key, value, timestamp FROM user_facts ORDER BY timestamp DESC"
            )
            rows = cur.fetchall()
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with out_path.open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["category", "key", "value", "timestamp"])
                for r in rows:
                    w.writerow([r["category"], r["key"], r["value"], r["timestamp"]])
            logger.info(f"Exported {len(rows)} facts to {out_path}")
            return len(rows)
        except Exception as e:
            logger.error(f"Export CSV failed: {e}", exc_info=True)
            return 0

    def vacuum(self) -> None:
        """Run a VACUUM to compact the DB (use when you see upgrade warnings)."""
        if not self.conn:
            return
        try:
            cur = self.conn.cursor()
            cur.execute("VACUUM;")
            self.conn.commit()
            logger.info("SQLite VACUUM complete.")
        except sqlite3.Error as e:
            logger.error(f"VACUUM failed: {e}", exc_info=True)

    # -----------------------------
    # Conversation History (Chroma)
    # -----------------------------
    def add_conversation(self, user_message: str, assistant_response: str):
        if not self.conversation_collection:
            logger.warning("ChromaDB unavailable.")
            return
        try:
            conv_id = f"conv_{datetime.now(timezone.utc).timestamp()}"
            doc = f"User: {user_message}\nWEXLEY: {assistant_response}"
            meta = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "user": user_message,
                "wexley": assistant_response,
            }
            self.conversation_collection.add(
                documents=[doc], metadatas=[meta], ids=[conv_id]
            )
            logger.debug(f"Stored convo {conv_id} in Chroma.")
        except Exception as e:
            logger.error(f"Chroma store error: {e}", exc_info=True)

    def search_conversations(self, query: str, n_results: int = 3) -> List[Dict[str, Any]]:
        if not self.conversation_collection:
            logger.warning("ChromaDB unavailable.")
            return []
        try:
            results = self.conversation_collection.query(
                query_texts=[query],
                n_results=n_results,
                include=["metadatas", "documents"],
            )
            convos: List[Dict[str, Any]] = []
            if results and results.get("ids") and results["ids"][0]:
                docs = results.get("documents", [[]])[0]
                metas = results.get("metadatas", [[]])[0]
                ids = results["ids"][0]
                for i, doc_id in enumerate(ids):
                    meta = metas[i] or {}
                    doc = docs[i] or ""
                    convos.append(
                        {
                            "id": doc_id,
                            "text": doc,
                            "user_message": meta.get("user", ""),
                            "assistant_response": meta.get("wexley", ""),
                            "timestamp": meta.get("timestamp", ""),
                        }
                    )
            return convos
        except Exception as e:
            logger.error(f"Chroma search error: {e}", exc_info=True)
            return []

    def get_relevant_context(self, query: str, max_convos: int = 2, max_facts: int = 3) -> str:
        """Build a lightweight context string combining explicit facts and relevant convos."""
        parts: List[str] = []
        # Explicit memories
        try:
            mems = self.get_all_explicit_memories()
            if mems:
                parts.append("## Explicitly Remembered:")
                parts.extend(f"- {m['content']}" for m in mems[-max_facts:])
        except Exception as e:
            logger.warning(f"Ctx explicit mem error: {e}")
        # Example preferences
        try:
            genre = self.get_fact("preference", "music_genre")
            if genre:
                parts.append(f"## Preferences:\n- Music: {genre}")
        except Exception as e:
            logger.warning(f"Ctx pref error: {e}")
        # Past convos
        try:
            convos = self.search_conversations(query, n_results=max_convos)
            if convos:
                parts.append("## Relevant Past Convos:")
                parts.extend(
                    f"- U: {c.get('user_message','')[:80]}... | W: {c.get('assistant_response','')[:80]}..."
                    for c in convos
                )
        except Exception as e:
            logger.warning(f"Ctx convo search error: {e}")
        ctx = "\n".join(parts)
        logger.debug(f"Context (len {len(ctx)}):\n{ctx[:200]}...")
        return ctx

    # -----------------------------
    # Learned Defaults
    # -----------------------------
    def confirm_learned_default(self, intent: str, preferred_tool: str) -> bool:
        if not self.conn:
            return False
        now = datetime.now(timezone.utc)
        logger.info(f"Confirming default: intent='{intent}', tool='{preferred_tool}'")
        try:
            cur = self.conn.cursor()
            cur.execute(
                """
                INSERT INTO learned_defaults (intent, preferred_tool, confirmation_count, last_confirmed)
                VALUES (?, ?, 1, ?)
                ON CONFLICT(intent) DO UPDATE SET
                    confirmation_count = confirmation_count + 1,
                    last_confirmed = excluded.last_confirmed,
                    preferred_tool = excluded.preferred_tool;
                """,
                (intent, preferred_tool, now),
            )
            cur.execute(
                "SELECT confirmation_count FROM learned_defaults WHERE intent = ?",
                (intent,),
            )
            row = cur.fetchone()
            if row and (row["confirmation_count"] or 0) >= CONFIRMATION_THRESHOLD:
                cur.execute(
                    "UPDATE learned_defaults SET is_default = TRUE WHERE intent = ?",
                    (intent,),
                )
                logger.info(f"Default threshold met for '{intent}'. Marked as default.")
            self.conn.commit()
            return True
        except sqlite3.Error as e:
            logger.error(f"Error confirming default '{intent}': {e}", exc_info=True)
            return False

    def get_learned_default(self, intent: str) -> Optional[str]:
        if not self.conn:
            return None
        try:
            cur = self.conn.cursor()
            cur.execute(
                "SELECT preferred_tool FROM learned_defaults WHERE intent = ? AND is_default = TRUE",
                (intent,),
            )
            row = cur.fetchone()
            if row:
                tool = row["preferred_tool"]
                logger.info(f"Found default for '{intent}': {tool}")
                return tool
            return None
        except sqlite3.Error as e:
            logger.error(f"Error getting default '{intent}': {e}", exc_info=True)
            return None

    # -----------------------------
    # Request logging
    # -----------------------------
    def log_request(
        self,
        intent: Optional[str],
        tool_used: Optional[str],
        request_text: Optional[str] = None,
        context_location: Optional[str] = None,
    ) -> bool:
        if not self.conn:
            return False
        now = datetime.now(timezone.utc)

        hour = now.hour
        is_weekday = now.weekday() < 5
        # More granular time context
        if 5 <= hour < 9 and is_weekday:
            ctx_time = "weekday_early_morning"
        elif 9 <= hour < 12 and is_weekday:
            ctx_time = "weekday_late_morning"
        elif 12 <= hour < 14 and is_weekday:
            ctx_time = "weekday_lunchtime"
        elif 14 <= hour < 17 and is_weekday:
            ctx_time = "weekday_afternoon"
        elif 17 <= hour < 21 and is_weekday:
            ctx_time = "weekday_evening"
        elif 21 <= hour or hour < 5:
            ctx_time = "night"
        elif 5 <= hour < 12 and not is_weekday:
            ctx_time = "weekend_morning"
        elif 12 <= hour < 17 and not is_weekday:
            ctx_time = "weekend_afternoon"
        elif 17 <= hour < 22 and not is_weekday:
            ctx_time = "weekend_evening"
        else:
            ctx_time = "other_time"

        sql = """
        INSERT INTO request_logs (timestamp, intent, tool_used, request_text, context_time, context_location)
        VALUES (?, ?, ?, ?, ?, ?);
        """
        try:
            cur = self.conn.cursor()
            cur.execute(
                sql, (now, intent, tool_used, request_text, ctx_time, context_location)
            )
            self.conn.commit()
            logger.info(f"Logged request: {intent} ({ctx_time})")
            return True
        except sqlite3.Error as e:
            logger.error(f"Error logging request: {e}", exc_info=True)
            return False

    # -----------------------------
    # Pattern Detection
    # -----------------------------
    def detect_patterns(self) -> List[Dict[str, Any]]:
        """
        Analyze recent request_logs to find recurring patterns (intent + context_time).
        Upsert potential patterns into recognized_patterns table.
        Returns a list of NEWLY detected patterns (those meeting threshold now).
        """
        if not self.conn:
            return []
        logger.info("Starting pattern detection...")
        newly_detected_patterns: List[Dict[str, Any]] = []
        cutoff_date = datetime.now(timezone.utc) - timedelta(days=PATTERN_RECENCY_DAYS)

        sql_find_patterns = """
        SELECT intent, context_time, COUNT(*) as count, MAX(timestamp) as last_occurrence
        FROM request_logs
        WHERE intent IS NOT NULL
          AND context_time IS NOT NULL
          AND timestamp >= ?
        GROUP BY intent, context_time
        HAVING COUNT(*) >= ?;
        """
        sql_upsert_pattern = """
        INSERT INTO recognized_patterns (intent, trigger_context, suggestion_count, last_triggered)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(intent, trigger_context) DO UPDATE SET
            suggestion_count = excluded.suggestion_count,
            last_triggered = excluded.last_triggered
        WHERE recognized_patterns.is_confirmed = FALSE;
        """
        sql_check_existing = """
        SELECT pattern_id, suggestion_count, is_confirmed
        FROM recognized_patterns
        WHERE intent = ? AND trigger_context = ?;
        """

        try:
            cur = self.conn.cursor()
            cur.execute(sql_find_patterns, (cutoff_date, PATTERN_DETECTION_THRESHOLD))
            potential_patterns = cur.fetchall()
            logger.info(
                f"Found {len(potential_patterns)} potential patterns meeting threshold in the last {PATTERN_RECENCY_DAYS} days."
            )

            if not potential_patterns:
                return []

            for pattern in potential_patterns:
                intent = pattern["intent"]
                context = pattern["context_time"]
                count = pattern["count"]
                last_occurrence = pattern["last_occurrence"]

                cur.execute(sql_check_existing, (intent, context))
                existing = cur.fetchone()

                is_newly_detected = False
                if existing:
                    if not existing["is_confirmed"] and existing["suggestion_count"] != count:
                        logger.debug(
                            f"Updating existing unconfirmed pattern: {intent} ({context}), "
                            f"count {existing['suggestion_count']} -> {count}"
                        )
                        cur.execute(
                            """
                            UPDATE recognized_patterns
                            SET suggestion_count = ?, last_triggered = ?
                            WHERE pattern_id = ? AND is_confirmed = FALSE;
                            """,
                            (count, last_occurrence, existing["pattern_id"]),
                        )
                        if (existing["suggestion_count"] or 0) < PATTERN_DETECTION_THRESHOLD <= count:
                            is_newly_detected = True
                    else:
                        logger.debug(
                            f"Skipping update for pattern: {intent} ({context}). "
                            f"Exists (confirmed={existing['is_confirmed']}) or count unchanged."
                        )
                        continue
                else:
                    logger.debug(
                        f"Inserting new potential pattern: {intent} ({context}), count {count}"
                    )
                    cur.execute(sql_upsert_pattern, (intent, context, count, last_occurrence))
                    is_newly_detected = True

                if is_newly_detected:
                    logger.info(
                        f"NEWLY DETECTED pattern: {intent} during {context} (count: {count})"
                    )
                    newly_detected_patterns.append(
                        {
                            "intent": intent,
                            "trigger_context": context,
                            "action_details": json.dumps(
                                {"query": f"Default action for {intent}"}
                            ),  # Placeholder
                            "suggestion_count": count,
                        }
                    )

            self.conn.commit()
            logger.info(
                f"Pattern detection complete. Found {len(newly_detected_patterns)} newly detected patterns."
            )
            return newly_detected_patterns

        except sqlite3.Error as e:
            logger.error(f"Error during pattern detection: {e}", exc_info=True)
            return []

    # -----------------------------
    # Confirmed Patterns
    # -----------------------------
    def get_confirmed_patterns(self) -> List[Dict[str, Any]]:
        """Retrieve patterns the user has confirmed as valid routines."""
        if not self.conn:
            return []
        sql = """
        SELECT pattern_id, intent, trigger_context, action_details, last_triggered
        FROM recognized_patterns
        WHERE is_confirmed = TRUE;
        """
        try:
            cur = self.conn.cursor()
            cur.execute(sql)
            rows = cur.fetchall()
            out: List[Dict[str, Any]] = []
            for r in rows:
                details = {}
                try:
                    details = json.loads(r["action_details"]) if r["action_details"] else {}
                except json.JSONDecodeError:
                    logger.warning(
                        f"Invalid JSON in action_details for pattern {r['pattern_id']}"
                    )
                out.append(
                    {
                        "pattern_id": r["pattern_id"],
                        "intent": r["intent"],
                        "trigger_context": r["trigger_context"],
                        "action_details": details,
                        "last_triggered": r["last_triggered"],
                    }
                )
            logger.info(f"Retrieved {len(out)} confirmed patterns.")
            return out
        except sqlite3.Error as e:
            logger.error(f"Error retrieving confirmed patterns: {e}", exc_info=True)
            return []

    def update_pattern_confirmation(self, intent: str, trigger_context: str, confirmed: bool) -> bool:
        """Mark a recognized pattern as confirmed (decline is currently a no-op)."""
        if not self.conn:
            return False
        logger.info(
            f"Updating pattern confirmation: {intent} ({trigger_context}) -> Confirmed={confirmed}"
        )
        if confirmed:
            sql = """
            UPDATE recognized_patterns
            SET is_confirmed = TRUE
            WHERE intent = ? AND trigger_context = ?;
            """
            try:
                cur = self.conn.cursor()
                cur.execute(sql, (intent, trigger_context))
                updated = cur.rowcount > 0
                self.conn.commit()
                if updated:
                    logger.info("Pattern marked as confirmed.")
                else:
                    logger.warning("Pattern not found to mark as confirmed.")
                return updated
            except sqlite3.Error as e:
                logger.error(f"Error confirming pattern: {e}", exc_info=True)
                return False
        else:
            logger.info("User declined pattern suggestion (no DB change implemented for decline yet).")
            return True
