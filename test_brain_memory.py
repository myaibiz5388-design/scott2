import tempfile
import sqlite3
import threading
import unittest
from pathlib import Path

from brain_memory import BrainMemory, DigitalBrain
from digital_brain_cli import IdleConsolidator


class BrainMemoryTests(unittest.TestCase):
    def test_persistence_and_conversation_recall(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "memory.db"
            with BrainMemory(database) as brain:
                memory_id = brain.remember_conversation(
                    "My favorite hobby is gardening.", "I'll remember your interest in gardening."
                )
            with BrainMemory(database) as brain:
                matches = brain.recall("What is my gardening hobby?")
                self.assertEqual(matches[0].memory.id, memory_id)
                self.assertIn("gardening", matches[0].matched_terms)
                self.assertIn("conversation", brain.respond("gardening"))

    def test_document_chunks_are_retrievable_with_source(self):
        with BrainMemory(":memory:") as brain:
            ids = brain.remember_document("Apples grow on trees. Carrots grow underground.", "garden.txt", 24)
            matches = brain.recall("carrots")
            self.assertGreater(len(ids), 1)
            self.assertEqual(matches[0].memory.source, "garden.txt")
            self.assertIn("Carrots", matches[0].memory.text)

    def test_unknown_queries_and_deletion(self):
        with BrainMemory(":memory:") as brain:
            memory_id = brain.remember_document("The ocean is blue.", "note")[0]
            self.assertEqual(brain.recall("volcano"), [])
            self.assertIn("couldn't find", brain.respond("volcano"))
            self.assertTrue(brain.forget(memory_id))
            self.assertFalse(brain.forget(memory_id))
            self.assertEqual(brain.recall("ocean"), [])

    def test_recall_uses_one_snapshot_during_concurrent_delete(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "memory.db"
            with sqlite3.connect(database) as connection:
                connection.execute("PRAGMA journal_mode = WAL")
            with BrainMemory(database) as brain:
                memory_id = brain.remember_message("unique snapshot words")
                writer = sqlite3.connect(database)
                writer.execute("PRAGMA foreign_keys = ON")

                def delete_before_frequency_read(statement):
                    if statement.startswith("SELECT term, COUNT(*) FROM memory_terms"):
                        writer.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
                        writer.commit()

                brain._connection.set_trace_callback(delete_before_frequency_read)
                try:
                    matches = brain.recall("unique")
                finally:
                    brain._connection.set_trace_callback(None)
                    writer.close()
                self.assertEqual([match.memory.id for match in matches], [memory_id])

    def test_recall_preserves_caller_transaction(self):
        with BrainMemory(":memory:") as brain:
            brain.remember_message("unique snapshot words")
            brain._connection.execute("CREATE TABLE caller_work (value TEXT)")
            brain._connection.execute("BEGIN")
            brain._connection.execute("INSERT INTO caller_work VALUES ('pending')")
            try:
                self.assertEqual(len(brain.recall("unique")), 1)
                self.assertTrue(brain._connection.in_transaction)
                self.assertEqual(
                    brain._connection.execute("SELECT value FROM caller_work").fetchone()[0],
                    "pending",
                )
            finally:
                brain._connection.rollback()

    def test_text_file_import_and_invalid_input(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "notes.txt"
            path.write_text("A telescope observes distant stars.", encoding="utf-8")
            with BrainMemory(":memory:") as brain:
                brain.remember_text_file(path)
                self.assertEqual(brain.recall("telescope")[0].memory.source, str(path))
                with self.assertRaises(FileNotFoundError):
                    brain.remember_text_file(path.parent / "missing.txt")
                with self.assertRaises(ValueError):
                    brain.remember_document(" ", "empty")
                with self.assertRaises(ValueError):
                    brain.remember_conversation("Hello", "")
                with self.assertRaises(ValueError):
                    brain.recall("stars", 0)

    def test_unicode_case_and_long_unbroken_words(self):
        with BrainMemory(":memory:") as brain:
            brain.remember_document("CAFÉ neurons", "note")
            self.assertEqual(len(brain.recall("café")), 1)
            self.assertEqual(len(brain.remember_document("abcdefghij", "long", 3)), 4)


class DigitalBrainTests(unittest.TestCase):
    def test_messages_are_stored_and_recalled_after_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "brain.db"
            with DigitalBrain(path) as brain:
                first = brain.process_message("I planted tomatoes yesterday.", source="chat 1")
                self.assertIsNotNone(first.stored_memory_id)
                self.assertEqual(first.direct_memories, ())
            with DigitalBrain(path) as brain:
                result = brain.process_message("What about the tomatoes?", remember=False)
                self.assertEqual(result.direct_memories[0].memory.id, first.stored_memory_id)
                self.assertIsNone(result.stored_memory_id)
                self.assertEqual(len(brain.memory.list_memories()), 1)

    def test_associated_memory_is_retrieved_from_shared_features(self):
        with DigitalBrain(":memory:") as brain:
            first = brain.process_message("Tomatoes need garden sunlight.")
            second = brain.process_message("Garden sunlight helps flowers.")
            result = brain.process_message("tomatoes", remember=False)
            self.assertEqual(result.direct_memories[0].memory.id, first.stored_memory_id)
            self.assertEqual(result.associated_memories[0].memory.id, second.stored_memory_id)
            self.assertEqual(result.associated_memories[0].linked_to, first.stored_memory_id)
            self.assertIn("Associated memories", result.text)
            self.assertTrue(brain.memory.forget(second.stored_memory_id))
            self.assertEqual(brain.process_message("tomatoes", remember=False).associated_memories, ())

    def test_working_memory_is_bounded_and_invalid_input_does_not_store(self):
        with DigitalBrain(":memory:", working_memory_size=2) as brain:
            brain.process_message("one")
            brain.process_message("two")
            brain.process_message("three", remember=False)
            self.assertEqual(brain.working_memory, ("two", "three"))
            self.assertEqual(len(brain.memory.list_memories()), 2)
            with self.assertRaises(ValueError):
                brain.process_message("  ")
            with self.assertRaises(ValueError):
                brain.process_message("valid text", source="")
            self.assertEqual(brain.working_memory, ("two", "three"))
            self.assertEqual(len(brain.memory.list_memories()), 2)

    def test_old_database_is_indexed_and_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "old.db"
            with sqlite3.connect(path) as db:
                db.execute(
                    """CREATE TABLE memories (
                        id INTEGER PRIMARY KEY, kind TEXT NOT NULL, source TEXT NOT NULL,
                        text TEXT NOT NULL, created_at TEXT NOT NULL
                    )"""
                )
                db.executemany(
                    "INSERT INTO memories VALUES (?, ?, ?, ?, ?)",
                    [
                        (1, "document", "old", "Tomatoes need garden sunlight.", "2024"),
                        (2, "document", "old", "Garden sunlight helps flowers.", "2024"),
                    ],
                )
            with DigitalBrain(path) as brain:
                result = brain.process_message("tomatoes", remember=False)
                self.assertEqual(result.direct_memories[0].memory.id, 1)
                self.assertEqual(result.associated_memories[0].memory.id, 2)
            with DigitalBrain(path) as brain:
                self.assertEqual(len(brain.memory.list_memories()), 2)
                self.assertEqual(len(brain.process_message("tomatoes", remember=False).associated_memories), 1)

    def test_idle_consolidation_restores_links_without_changing_content(self):
        with BrainMemory(":memory:") as memory:
            first = memory.remember_message("Tomatoes need garden sunlight.")
            second = memory.remember_message("Garden sunlight helps flowers.")
            before = memory.list_memories()
            with memory._connection:
                memory._connection.execute("DELETE FROM memory_links")
            cursor = memory.consolidate(limit=1)
            self.assertEqual(cursor, first)
            self.assertEqual(memory.associated(memory.recall("tomatoes"))[0].memory.id, second)
            self.assertEqual(memory.list_memories(), before)
            self.assertEqual(memory.consolidate(after_id=cursor, limit=1), second)
            self.assertEqual(memory.consolidate(after_id=second), 0)

    def test_background_worker_runs_and_stops(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "brain.db"
            with BrainMemory(path) as memory:
                first = memory.remember_message("Tomatoes need garden sunlight.")
                second = memory.remember_message("Garden sunlight helps flowers.")
                with memory._connection:
                    memory._connection.execute("DELETE FROM memory_links")
                worker = IdleConsolidator(path, interval=0.01)
                worker.start()
                try:
                    deadline = threading.Event()
                    for _ in range(100):
                        if memory.associated(memory.recall("tomatoes")):
                            break
                        deadline.wait(0.01)
                    self.assertEqual(memory.associated(memory.recall("tomatoes"))[0].memory.id, second)
                    self.assertEqual(memory.list_memories()[0].id, first)
                finally:
                    worker.stop()
                self.assertIsNone(worker.error)
                self.assertGreater(worker.cycles_completed, 0)


if __name__ == "__main__":
    unittest.main()
