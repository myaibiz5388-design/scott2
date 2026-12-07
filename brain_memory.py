"""A small, local memory system inspired by aspects of human memory."""

from __future__ import annotations

from collections import Counter
from collections import deque
from contextlib import contextmanager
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


@dataclass(frozen=True)
class AssociatedMemory:
    memory: Memory
    linked_to: int
    shared_terms: int


@dataclass(frozen=True)
class BrainResponse:
    text: str
    direct_memories: tuple[MemoryMatch, ...]
    associated_memories: tuple[AssociatedMemory, ...]
    stored_memory_id: int | None


class BrainMemory:
    """Store experiences in SQLite and retrieve them by shared words.

    Retrieval is lexical rather than semantic; it does not train a model.
    """

    def __init__(self, path: str | Path):
        self.path = str(path)
        self._connection = sqlite3.connect(self.path)
        self._connection.execute("PRAGMA foreign_keys = ON")
        self._connection.execute(
            """CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY,
                kind TEXT NOT NULL,
                source TEXT NOT NULL,
                text TEXT NOT NULL,
                created_at TEXT NOT NULL
            )"""
        )
        with self._connection:
            self._connection.execute(
                """CREATE TABLE IF NOT EXISTS indexed_memories (
                    memory_id INTEGER PRIMARY KEY REFERENCES memories(id) ON DELETE CASCADE
                )"""
            )
            self._connection.execute(
                """CREATE TABLE IF NOT EXISTS memory_terms (
                    memory_id INTEGER NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
                    term TEXT NOT NULL,
                    PRIMARY KEY (memory_id, term)
                )"""
            )
            self._connection.execute(
                "CREATE INDEX IF NOT EXISTS memory_terms_by_term ON memory_terms(term)"
            )
            self._connection.execute(
                """CREATE TABLE IF NOT EXISTS memory_links (
                    first_id INTEGER NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
                    second_id INTEGER NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
                    shared_terms INTEGER NOT NULL,
                    PRIMARY KEY (first_id, second_id),
                    CHECK (first_id < second_id)
                )"""
            )
            self._connection.execute(
                "CREATE INDEX IF NOT EXISTS memory_links_by_second ON memory_links(second_id)"
            )
            unindexed = self._connection.execute(
                """SELECT id, text FROM memories
                   WHERE id NOT IN (SELECT memory_id FROM indexed_memories) ORDER BY id"""
            ).fetchall()
            for memory_id, text in unindexed:
                self._index_memory(memory_id, text)

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> BrainMemory:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def _index_memory(self, memory_id: int, text: str) -> None:
        terms = _terms(text)
        self._connection.execute(
            "INSERT INTO indexed_memories (memory_id) VALUES (?)", (memory_id,)
        )
        self._connection.executemany(
            "INSERT INTO memory_terms (memory_id, term) VALUES (?, ?)",
            ((memory_id, term) for term in terms),
        )
        self._associate_memory(memory_id)

    def _associate_memory(self, memory_id: int) -> None:
        related = self._connection.execute(
            """SELECT other.memory_id, COUNT(*) AS overlap
               FROM memory_terms AS current
               JOIN memory_terms AS other ON current.term = other.term
               WHERE current.memory_id = ? AND other.memory_id != ?
               GROUP BY other.memory_id
               HAVING COUNT(*) >= 2
               ORDER BY overlap DESC, other.memory_id
               LIMIT 8""",
            (memory_id, memory_id),
        )
        for other_id, overlap in related:
            first_id, second_id = sorted((memory_id, other_id))
            self._connection.execute(
                """INSERT OR IGNORE INTO memory_links (first_id, second_id, shared_terms)
                   VALUES (?, ?, ?)""",
                (first_id, second_id, overlap),
            )

    def consolidate(self, after_id: int = 0, limit: int = 20) -> int:
        """Revisit a batch of memory associations and return the next cursor.

        A zero cursor means the end was reached; a later cycle can start again.
        No memories are changed or invented.
        """
        if after_id < 0 or limit < 1:
            raise ValueError("after_id must be nonnegative and limit must be positive")
        with self._connection:
            self._connection.execute("BEGIN IMMEDIATE")
            ids = [
                row[0] for row in self._connection.execute(
                    "SELECT id FROM memories WHERE id > ? ORDER BY id LIMIT ?", (after_id, limit)
                )
            ]
            for memory_id in ids:
                self._associate_memory(memory_id)
        return ids[-1] if ids else 0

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
                memory_id = cursor.lastrowid
                if memory_id is None:
                    raise RuntimeError("SQLite did not return a memory ID")
                self._index_memory(memory_id, text.strip())
                ids.append(memory_id)
        return ids

    def remember_message(self, text: str, source: str = "conversation") -> int:
        return self._store_many("message", source, [text])[0]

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

    @contextmanager
    def _read_snapshot(self):
        self._connection.execute("SAVEPOINT recall_snapshot")
        try:
            yield
        except BaseException:
            self._connection.execute("ROLLBACK TO recall_snapshot")
            raise
        finally:
            self._connection.execute("RELEASE recall_snapshot")

    def recall(self, query: str, limit: int = 5) -> list[MemoryMatch]:
        """Rank stored memories by TF-IDF cosine similarity with the query."""
        with self._read_snapshot():
            return self._recall(query, limit)

    def _recall(self, query: str, limit: int) -> list[MemoryMatch]:
        if limit < 1:
            raise ValueError("limit must be positive")
        query_terms = _terms(query)
        if not query_terms:
            return []
        candidate_ids: set[int] = set()
        for term in query_terms:
            candidate_ids.update(
                row[0] for row in self._connection.execute(
                    "SELECT memory_id FROM memory_terms WHERE term = ?", (term,)
                )
            )
        if not candidate_ids:
            return []
        memories = []
        ordered_ids = sorted(candidate_ids)
        for start in range(0, len(ordered_ids), 500):
            batch = ordered_ids[start:start + 500]
            placeholders = ",".join("?" for _ in batch)
            rows = self._connection.execute(
                f"SELECT id, kind, source, text, created_at FROM memories WHERE id IN ({placeholders})",
                batch,
            )
            memories.extend(Memory(*row) for row in rows)
        documents = [_terms(memory.text) for memory in memories]
        relevant = set(query_terms)
        for document in documents:
            relevant.update(document)
        relevant_terms = sorted(relevant)
        document_frequency: dict[str, int] = {}
        for start in range(0, len(relevant_terms), 500):
            batch = relevant_terms[start:start + 500]
            placeholders = ",".join("?" for _ in batch)
            rows = self._connection.execute(
                f"""SELECT term, COUNT(*) FROM memory_terms
                    WHERE term IN ({placeholders}) GROUP BY term""",
                batch,
            )
            document_frequency.update(rows)
        total_memories = self._connection.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
        idf = {
            term: math.log((total_memories + 1) / (count + 1)) + 1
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

    def associated(self, memories: Iterable[MemoryMatch], limit: int = 3) -> list[AssociatedMemory]:
        """Return one-hop associations created from at least two shared words."""
        if limit < 1:
            raise ValueError("limit must be positive")
        matches = list(memories)
        direct_ids = {match.memory.id for match in matches}
        candidates: dict[int, AssociatedMemory] = {}
        for match in matches:
            memory_id = match.memory.id
            rows = self._connection.execute(
                """SELECT m.id, m.kind, m.source, m.text, m.created_at, link.shared_terms
                   FROM memory_links AS link
                   JOIN memories AS m
                     ON m.id = CASE WHEN link.first_id = ? THEN link.second_id ELSE link.first_id END
                   WHERE link.first_id = ? OR link.second_id = ?
                   ORDER BY link.shared_terms DESC, m.id""",
                (memory_id, memory_id, memory_id),
            )
            for row in rows:
                memory = Memory(*row[:5])
                if memory.id in direct_ids:
                    continue
                candidate = AssociatedMemory(memory, memory_id, row[5])
                previous = candidates.get(memory.id)
                if previous is None or candidate.shared_terms > previous.shared_terms:
                    candidates[memory.id] = candidate
        return sorted(
            candidates.values(), key=lambda item: (-item.shared_terms, item.memory.id)
        )[:limit]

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


class DigitalBrain:
    """Coordinate text input, bounded working memory, storage, and recall."""

    def __init__(self, path: str | Path, working_memory_size: int = 5):
        if working_memory_size < 1:
            raise ValueError("working_memory_size must be positive")
        self.memory = BrainMemory(path)
        self._working_memory: deque[str] = deque(maxlen=working_memory_size)

    @property
    def working_memory(self) -> tuple[str, ...]:
        return tuple(self._working_memory)

    def close(self) -> None:
        self.memory.close()

    def __enter__(self) -> DigitalBrain:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def process_message(
        self, text: str, source: str = "conversation", *, remember: bool = True
    ) -> BrainResponse:
        """Recall prior memories, then optionally store this incoming message."""
        if not text.strip():
            raise ValueError("Message must not be empty")
        direct = tuple(self.memory.recall(text, limit=3))
        associated = tuple(self.memory.associated(direct, limit=3))
        memory_id = self.memory.remember_message(text, source) if remember else None
        self._working_memory.append(text.strip())

        if direct:
            lines = ["Related prior memories (word matches; not verified answers):"]
            for match in direct:
                memory = match.memory
                lines.append(
                    f"\n[{memory.id}] {memory.kind} | {memory.source}\n"
                    f"{memory.text}\nMatched words: {', '.join(match.matched_terms)}"
                )
            if associated:
                lines.append("\nAssociated memories (linked by shared words):")
                for link in associated:
                    memory = link.memory
                    lines.append(
                        f"\n[{memory.id}] {memory.kind} | {memory.source}\n"
                        f"{memory.text}\nLinked to memory [{link.linked_to}]"
                    )
        else:
            lines = ["No related prior memory found."]
        if memory_id is not None:
            lines.append(f"\nIncoming message saved as memory [{memory_id}].")
        return BrainResponse("\n".join(lines), direct, associated, memory_id)
