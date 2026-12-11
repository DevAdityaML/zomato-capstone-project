"""Part D task 2: build (or rebuild) the persisted Chroma index of the help-centre corpus with one command.

Run from the repository root:  PYTHONPATH=. python scripts/partD_build_index.py
Creates chroma_store/ (gitignored) and writes the 'index' section of reports/partD_support_assistant.md.
"""
import numpy as np
import pandas as pd

from app.partd import ORDER, REPORT, TITLE
from app.retrieval import (CHROMA_DIR, COLLECTION, EMBED_MODEL, build_collection, dense_search, embed,
                           load_corpus, recursive_split)
from src.reporting import Report, write_section

docs = load_corpus()
vectors = embed(d["indexed"] for d in docs)
dim = vectors.shape[1]
norms = np.linalg.norm(vectors, axis=1)
assert dim == 384, f"unexpected embedding dimension {dim}"
assert np.all(np.abs(norms - 1) < 1e-6), "embeddings are not unit length"

max_text = max(len(d["text"]) for d in docs)
max_indexed = max(len(d["indexed"]) for d in docs)
chunks_text = sum(len(recursive_split(d["text"], 300)) for d in docs)
chunks_indexed = sum(len(recursive_split(d["indexed"], 300)) for d in docs)
assert chunks_text == len(docs) and chunks_indexed == len(docs), "a document was split"

col = build_collection(docs, vectors)
count = col.count()
assert count == len(docs)
space = col.configuration.get("hnsw", {}).get("space") if hasattr(col, "configuration") else None
FILTER_Q = "How long until my cancelled order's money comes back?"
filtered = dense_search(FILTER_Q, k=5, where={"category": "RF"})
assert all(doc_id.startswith("ZPOL-RF") for doc_id, _ in filtered)
print(f"Index built: {count} documents in collection '{COLLECTION}' ({CHROMA_DIR}/), dim {dim}, cosine space "
      f"{space}; longest text {max_text} / indexed {max_indexed} chars; chunks {chunks_text} and {chunks_indexed}")
print(f"Filtered query (category RF): {[(i, round(s, 4)) for i, s in filtered]}")

rep = Report("index")
rep.h("2. Retrieval index (task 2)")
rep.p(f"Corpus: the {len(docs)} documents of `data/help_center.json`, each indexed as the string "
      f"`<doc_id>: <text>` (for example `{docs[15]['indexed'][:60]}...`), because customers quote policy identifiers "
      f"and the identifier is part of what they search for. The same strings are used by every retriever and by the "
      f"threshold guardrail.")
rep.p(f"Embeddings: `{EMBED_MODEL}` (sentence-transformers, CPU) with `normalize_embeddings=True`, the same model "
      f"for documents and queries. Asserted: dimension **{dim}**, and every vector has unit length within 1e-6 "
      f"(norms between {norms.min():.7f} and {norms.max():.7f}).")
rep.p("**Chunking check** (a recursive character splitter, `app/retrieval.py::recursive_split`, chunk size 300):")
rep.table(pd.DataFrame([
    {"string": "policy text alone", "longest (characters)": max_text, "chunks for 18 documents": chunks_text},
    {"string": "indexed string `<doc_id>: <text>`", "longest (characters)": max_indexed, "chunks for 18 documents": chunks_indexed},
]))
rep.p(f"The longest string ({max_indexed} characters) is well under 300, so the splitter leaves all 18 documents as "
      f"single chunks either way: one document is one chunk. Splitting would only damage them: each policy is one "
      f"self-contained rule (a condition plus its outcome, such as a refund window), and cutting it would separate "
      f"the condition from the outcome and let a retriever return half a rule.")
rep.p(f"Vector store: a persisted ChromaDB collection `{COLLECTION}` in `{CHROMA_DIR}/`, created with "
      f"`configuration={{\"hnsw\": {{\"space\": \"cosine\"}}}}` (Chroma's default would be squared Euclidean), so "
      f"**similarity = 1 - distance**. Metadata per document: `{{\"category\": <two letters after ZPOL->}}`. The "
      f"folder is gitignored; `scripts/partD_build_index.py` rebuilds it with one command.")
rep.p(f"**Collection count:** {count}.")
rep.p(f"**Metadata-filtered query** - `{FILTER_Q}` restricted with `where={{\"category\": \"RF\"}}` (refund "
      f"policies only), top 5:")
rep.table(pd.DataFrame([{"rank": n + 1, "doc_id": i, "cosine similarity": s} for n, (i, s) in enumerate(filtered)]))
write_section(REPORT, "index", rep.body(), TITLE, ORDER)
print(f"Index section written to {REPORT}")