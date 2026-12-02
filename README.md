# Public Documentation RAG Assistant

Retrieve technical answers as verbatim passages with section links from the official Python 3.12 documentation. The crawler bounds the number and size of pages, then stores a local snapshot for offline querying.

```powershell
python -m unittest -v
python docqa.py index --pages 3 --out local-index.json
python docqa.py ask --index local-index.json "How does Path.resolve handle symlinks?"
```

Retrieval combines IDF-weighted token matches and signed character trigram embeddings, then reranks the shortlist by query coverage. The answer is extractive so readers can verify every quotation at its source. A missing lexical match yields an explicit abstention. The system uses lexical heuristics and can surface an unrelated passage that shares query terms. It does not claim semantic entailment and ships without a generative model.

The corpus comes from the [Python documentation](https://docs.python.org/3.12/download.html) and remains subject to its published licenses. The repository distributes source code and synthetic test fixtures. Keep downloaded indexes local.
