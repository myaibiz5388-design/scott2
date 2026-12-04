"""A small, local memory system inspired by aspects of human memory."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import math
from pathlib import Path
import re
import sqlite3
from typing import Iterable


_WORDS = re.compile(r"[^\W_]+", re.UNICODE)
_STOP_WORDS = frozenset(
    "a an and are as at be by for from how i in is it of on or that the "
    "this to was what when where which who with you your".split()
)


def _terms(text: str) -> Counter[str]:
    return Counter(word for word in _WORDS.findall(text.casefold()) if word not in _STOP_WORDS)


@dataclass(frozen=True)
class Memory:
    id: int
    kind: str
    source: str
    text: str
    created_at: str


@dataclass(frozen=True)
class MemoryMatch:
    memory: Memory
    score: float
    matched_terms: tuple[str, ...]


class BrainMemory:
    """Store experiences in SQLite and retrieve them by shared words.

    Retrieval is lexical rather than semantic; it does not train a model.
    """

    def __init__(self, path: str | Path):
        self.path = str(path)
        self._connection = sqlite3.connect(self.path)
        self._connection.execute(
            """CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY,
                kind TEXT NOT NULL,
                source TEXT NOT NULL,
                text TEXT NOT NULL,
                created_at TEXT NOT NULL
            )"""
        )
        self._connection.commit()

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> BrainMemory:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def _store_many(self, kind: str, source: str, texts: Iterable[str]) -> list[int]:
        if not source.strip():
            raise ValueError("A source is required")
        texts = list(texts)
        if not texts or any(not text.strip() for text in texts):
            raise ValueError("Memory text must not be empty")
        now = datetime.now(timezone.utc).isoformat()
        ids = []
        with self._connection:
            for text in texts:
                cursor = self._connection.execute(
                    "INSERT INTO memories (kind, source, text, created_at) VALUES (?, ?, ?, ?)",
                    (kind, source.strip(), text.strip(), now),
                )
                ids.append(cursor.lastrowid)
        return ids

    def remember_conversation(self, user_text: str, assistant_text: str, source: str = "conversation") -> int:
        if not user_text.strip() or not assistant_text.strip():
            raise ValueError("Both conversation messages are required")
        return self._store_many(
            "conversation", source, [f"User: {user_text.strip()}\nAssistant: {assistant_text.strip()}"]
        )[0]

    def remember_document(self, text: str, source: str, chunk_size: int = 1000) -> list[int]:
        """Store a document in consecutive, word-boundary-aware chunks."""
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        text = text.strip()
        if not text:
            raise ValueError("Document text must not be empty")
        chunks = []
        while text:
            if len(text) <= chunk_size:
                chunks.append(text)
                break
            split = text.rfind(" ", 0, chunk_size + 1)
            if split <= 0:
                split = chunk_size
            chunks.append(text[:split].strip())
            text = text[split:].strip()
        return self._store_many("document", source, chunks)

    def remember_text_file(self, path: str | Path, chunk_size: int = 1000) -> list[int]:
        path = Path(path)
        return self.remember_document(path.read_text(encoding="utf-8"), str(path), chunk_size)

    def list_memories(self) -> list[Memory]:
        rows = self._connection.execute(
            "SELECT id, kind, source, text, created_at FROM memories ORDER BY id"
        )
        return [Memory(*row) for row in rows]

    def forget(self, memory_id: int) -> bool:
        with self._connection:
            cursor = self._connection.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
        return cursor.rowcount > 0

    def recall(self, query: str, limit: int = 5) -> list[MemoryMatch]:
        """Rank stored memories by TF-IDF cosine similarity with the query."""
        if limit < 1:
            raise ValueError("limit must be positive")
        query_terms = _terms(query)
        if not query_terms:
            return []
        memories = self.list_memories()
        documents = [_terms(memory.text) for memory in memories]
        document_frequency = Counter(
            term for document in documents for term in document.keys()
        )
        idf = {
            term: math.log((len(documents) + 1) / (count + 1)) + 1
            for term, count in document_frequency.items()
        }
        query_weights = {term: count * idf.get(term, 1.0) for term, count in query_terms.items()}
        query_norm = math.sqrt(sum(weight * weight for weight in query_weights.values()))
        matches = []
        for memory, document in zip(memories, documents):
            shared = query_terms.keys() & document.keys()
            if not shared:
                continue
            doc_weights = {term: count * idf[term] for term, count in document.items()}
            doc_norm = math.sqrt(sum(weight * weight for weight in doc_weights.values()))
            score = sum(query_weights[term] * doc_weights[term] for term in shared) / (query_norm * doc_norm)
            matches.append(MemoryMatch(memory, score, tuple(sorted(shared))))
        return sorted(matches, key=lambda match: (-match.score, match.memory.id))[:limit]

    def respond(self, query: str, limit: int = 3) -> str:
        """Return a source-attributed extractive response; no text is generated."""
        matches = self.recall(query, limit)
        if not matches:
            return "I couldn't find a related memory. Add information or try different words."
        lines = ["Related stored memories (word matches, not verified answers):"]
        for match in matches:
            memory = match.memory
            lines.append(
                f"\n[{memory.id}] {memory.kind} | {memory.source} | {memory.created_at}\n"
                f"{memory.text}\nMatched words: {', '.join(match.matched_terms)}"
            )
        return "\n".join(lines)
