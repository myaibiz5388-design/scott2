# scott2

## Connected brain-inspired prototype

`BrainMemory.ipynb` demonstrates connected text input, bounded working memory,
persistent experience storage, and associative recall. `brain_memory.py` stores
conversations and plain-text documents in SQLite. Incoming messages passed to
`DigitalBrain.process_message` are saved by default; use `remember=False` for
temporary queries. Each new memory is linked to up to eight earlier memories
sharing at least two non-stop words. Retrieval shows direct matches and one-hop
associations separately, with sources. It quotes stored passages; it does not
generate or verify answers.

Open the notebook from a checkout of this repository and run the cells in order
with Python 3.10 or later. No third-party Python packages are needed for the
memory engine. In Colab, upload `brain_memory.py` alongside the notebook or use
a repository checkout. Set `MEMORY_PATH` to persistent storage (such as mounted
Drive) if memories must survive a runtime reset. The database is unencrypted,
so keep it private and obtain permission before storing others' conversations.

For an interactive process on your own computer, run:

```sh
python digital_brain_cli.py --database brain_memories.sqlite3
```

It saves typed messages and periodically revisits existing memory associations
in small batches while waiting. This is a simple maintenance process, not
biological sleep or generation of new facts. Type `:quit` to stop. It only
runs while the process and computer are awake; restart it to resume from the
same database. It cannot guarantee uninterrupted operation.

To measure local processing latency, including saving messages, run:

```sh
python benchmark_brain.py --memories 1000 --queries 100
```

This uses temporary synthetic data and reports median, 95th-percentile, and
maximum times. Results depend on the machine, workload, storage, and data;
the benchmark is not a general latency guarantee.

Run the automated checks with:

```sh
python -m unittest -v test_brain_memory
```

This is an early functional prototype, not a complete human brain or a trained
language model. It does not understand meaning, process audio, autonomously
learn, or provide medical advice. Recall uses an index to select candidates,
but a general speed improvement has not been established. Deleting a memory
removes the database record, but is not secure erasure from the database file or
backups. The original `DRUGUntitled2.ipynb` remains available unchanged.

The design is loosely informed by the [NIH overview of brain
regions](https://www.ninds.nih.gov/health-information/public-education/brain-basics/brain-basics-know-your-brain)
and research on [hippocampal and cortical memory
networks](https://pmc.ncbi.nlm.nih.gov/articles/PMC6450667/). The software
components are functional analogies, not biological simulations.