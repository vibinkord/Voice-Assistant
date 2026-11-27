"""SQLite-backed facts, conversation snippets, and semantic retrieval."""

from __future__ import annotations

import json
import logging
import math
import re
import sqlite3
import time
from pathlib import Path

import ollama

from jarvis.core.config import CONFIG
from jarvis.tools.registry import tool

logger = logging.getLogger(__name__)


class MemoryStore:
    def __init__(self, database_path: Path = CONFIG.database_path, embedding_model: str = CONFIG.embedding_model):
        self.database_path = Path(database_path)
        self.embedding_model = embedding_model
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY,
                    fact TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    embedding TEXT,
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS turns (
                    id INTEGER PRIMARY KEY,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                """
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.database_path, timeout=10)

    def _embed(self, text: str) -> list[float] | None:
        try:
            result = ollama.embed(model=self.embedding_model, input=text)
            embeddings = (
                result.get("embeddings", [])
                if isinstance(result, dict)
                else getattr(result, "embeddings", [])
            )
            return list(embeddings[0]) if embeddings else None
        except Exception as exc:
            logger.info("Embedding model unavailable; using keyword retrieval: %s", exc)
            return None

    def remember(self, fact: str) -> str:
        clean = fact.strip(" .!?,")
        if not clean:
            return "You didn't tell me what to remember, sir."
        vector = self._embed(clean)
        with self._connect() as db:
            db.execute(
                "INSERT OR IGNORE INTO memories(fact, embedding, created_at) VALUES (?, ?, ?)",
                (clean, json.dumps(vector) if vector else None, time.time()),
            )
        return f"Noted, sir. I'll remember that {clean}."

    def forget(self, keyword: str) -> str:
        clean = keyword.strip(" .!?,")
        if not clean:
            return "Tell me what you'd like me to forget, sir."
        with self._connect() as db:
            cursor = db.execute("DELETE FROM memories WHERE fact LIKE ?", (f"%{clean}%",))
        return f"Cleared {cursor.rowcount} matching note(s), sir." if cursor.rowcount else "I couldn't find that note, sir."

    def list_memories(self) -> str:
        with self._connect() as db:
            rows = db.execute("SELECT fact FROM memories ORDER BY created_at DESC LIMIT 5").fetchall()
        return "My memory bank is empty, sir." if not rows else "Here is what I have noted, sir: " + "; ".join(r[0] for r in rows)

    @staticmethod
    def _cosine(left: list[float], right: list[float]) -> float:
        denominator = math.sqrt(sum(x * x for x in left) * sum(y * y for y in right))
        return sum(x * y for x, y in zip(left, right)) / denominator if denominator else 0.0

    def retrieve(self, query: str, top_k: int = CONFIG.memory_top_k) -> list[str]:
        with self._connect() as db:
            rows = db.execute("SELECT fact, embedding FROM memories").fetchall()
        if not rows:
            return []
        query_vector = self._embed(query)
        if query_vector:
            scored = []
            for fact, encoded in rows:
                if encoded:
                    vector = json.loads(encoded)
                    if len(vector) == len(query_vector):
                        scored.append((self._cosine(query_vector, vector), fact))
            if scored:
                return [fact for _, fact in sorted(scored, reverse=True)[:top_k]]
        terms = set(re.findall(r"\w+", query.lower()))
        ranked = sorted(
            ((len(terms & set(re.findall(r"\w+", fact.lower()))), fact) for fact, _ in rows),
            reverse=True,
        )
        return [fact for score, fact in ranked[:top_k] if score > 0]

    def prompt_block(self, query: str) -> str:
        facts = self.retrieve(query, CONFIG.memory_top_k)
        return "Relevant remembered facts: " + "; ".join(facts) if facts else ""

    def save_turns(self, turns: list[dict[str, str]], max_turns: int = 12) -> None:
        clean = [t for t in turns if t.get("role") in {"user", "assistant"} and t.get("content")]
        with self._connect() as db:
            db.execute("DELETE FROM turns")
            db.executemany(
                "INSERT INTO turns(role, content, created_at) VALUES (?, ?, ?)",
                [(t["role"], t["content"], time.time()) for t in clean[-max_turns:]],
            )

    def load_turns(self, max_turns: int = 12) -> list[dict[str, str]]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT role, content FROM turns ORDER BY id DESC LIMIT ?", (max_turns,)
            ).fetchall()
        return [{"role": role, "content": content} for role, content in reversed(rows)]

    def close(self) -> None:
        """SQLite connections are scoped per operation; included for lifecycle symmetry."""


_tool_memory: MemoryStore | None = None


def _memory_store() -> MemoryStore:
    global _tool_memory
    if _tool_memory is None:
        _tool_memory = MemoryStore()
    return _tool_memory


@tool(risk="safe")
def remember_fact(fact: str) -> str:
    """Save a personal fact or preference to persistent memory.

    Args:
        fact: The fact, note, or preference to remember
    """
    return _memory_store().remember(fact)


@tool(risk="safe")
def forget_fact(keyword: str) -> str:
    """Remove saved facts matching a word or phrase.

    Args:
        keyword: Word or phrase identifying a memory
    """
    return _memory_store().forget(keyword)


@tool(risk="safe")
def list_memories() -> str:
    """List the most recently saved personal notes."""
    return _memory_store().list_memories()
