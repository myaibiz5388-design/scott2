# scott2

## Brain-inspired memory prototype

`BrainMemory.ipynb` demonstrates an early memory system for conversations and
plain-text documents. `brain_memory.py` stores memories in a local SQLite
database and retrieves related passages using shared words. The response quotes
stored passages with their sources; it does not generate or verify answers.

Open the notebook from a checkout of this repository and run the cells in order
with Python 3.10 or later. No third-party Python packages are needed for the
memory engine. In Colab, upload `brain_memory.py` alongside the notebook or use
a repository checkout. Set `MEMORY_PATH` to persistent storage (such as mounted
Drive) if memories must survive a runtime reset. The database is unencrypted,
so keep it private and obtain permission before storing others' conversations.

Run the automated checks with:

```sh
python -m unittest -v test_brain_memory
```

This is a prototype, not a simulation of a human brain or a trained language
model. It does not understand meaning, autonomously learn, or provide medical
advice. Deleting a memory removes the database record, but is not secure erasure
from the database file or backups. The original `DRUGUntitled2.ipynb` remains
available unchanged.