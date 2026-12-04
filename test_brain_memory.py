import tempfile
import unittest
from pathlib import Path

from brain_memory import BrainMemory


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


if __name__ == "__main__":
    unittest.main()
