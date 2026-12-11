"""Retrieval over the help-centre corpus (Part D tasks 2-3): index, dense, BM25, hybrid (RRF) and re-ranked.

Every document is indexed as the string "<doc_id>: <text>" because customers quote policy identifiers.
The Chroma collection lives in chroma_store/ (gitignored); scripts/partD_build_index.py rebuilds it.
"""
import json
import re

import numpy as np

CORPUS_PATH = "data/help_center.json"
GOLDEN_PATH = "data/golden_set.json"
CHROMA_DIR = "chroma_store"
COLLECTION = "help_center"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RRF_K = 60
TOP_K = 10

_CACHE = {}


# ---------------------------------------------------------------- corpus and chunking
def load_corpus():
    with open(CORPUS_PATH, encoding="utf-8") as f:
        docs = json.load(f)
    for d in docs:
        d["indexed"] = f"{d['doc_id']}: {d['text']}"
        d["category"] = d["doc_id"].split("-")[1]          # the two letters after ZPOL-, e.g. RF, DL, PY
    return docs


def load_golden():
    with open(GOLDEN_PATH, encoding="utf-8") as f:
        return json.load(f)


def recursive_split(text, chunk_size=300, separators=("\n\n", "\n", " ", "")):
    """Minimal recursive character splitter: keep text whole if it fits, else split on the first separator
    present and merge pieces back up to chunk_size, recursing into any piece that is still too long."""
    if len(text) <= chunk_size:
        return [text]
    sep = next((s for s in separators if s == "" or s in text), "")
    pieces = list(text) if sep == "" else text.split(sep)
    chunks, current = [], ""
    for piece in pieces:
        candidate = piece if not current else current + sep + piece
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
            if len(piece) > chunk_size:
                chunks.extend(recursive_split(piece, chunk_size, separators[separators.index(sep) + 1:]))
                current = ""
            else:
                current = piece
    if current:
        chunks.append(current)
    return chunks


# ---------------------------------------------------------------- models (loaded once)
def embedder():
    if "embedder" not in _CACHE:
        from sentence_transformers import SentenceTransformer
        _CACHE["embedder"] = SentenceTransformer(EMBED_MODEL, device="cpu")
    return _CACHE["embedder"]


def embed(texts):
    """Unit-length embeddings; the same model is used for documents and queries."""
    return embedder().encode(list(texts), normalize_embeddings=True, convert_to_numpy=True)


def reranker():
    if "reranker" not in _CACHE:
        from sentence_transformers import CrossEncoder
        _CACHE["reranker"] = CrossEncoder(RERANK_MODEL, device="cpu")
    return _CACHE["reranker"]


# ---------------------------------------------------------------- Chroma index
def build_collection(docs, vectors):
    import chromadb
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    if COLLECTION in [c.name for c in client.list_collections()]:
        client.delete_collection(COLLECTION)
    col = client.create_collection(name=COLLECTION, configuration={"hnsw": {"space": "cosine"}},
                                   embedding_function=None)
    col.add(ids=[d["doc_id"] for d in docs], documents=[d["indexed"] for d in docs],
            embeddings=vectors.tolist(), metadatas=[{"category": d["category"]} for d in docs])
    return col


def collection():
    if "collection" not in _CACHE:
        import chromadb
        _CACHE["collection"] = chromadb.PersistentClient(path=CHROMA_DIR).get_collection(COLLECTION)
    return _CACHE["collection"]


def dense_search(query, k=TOP_K, where=None):
    """[(doc_id, cosine similarity)] best first; similarity = 1 - Chroma cosine distance."""
    res = collection().query(query_embeddings=embed([query]).tolist(), n_results=k, where=where)
    return [(i, 1.0 - d) for i, d in zip(res["ids"][0], res["distances"][0])]


# ---------------------------------------------------------------- BM25
def tokenize(text):
    """Letters-and-digits tokens, so ZPOL-GC-04 becomes zpol, gc, 04 (a whitespace split would keep it whole)."""
    return re.findall(r"[a-z0-9]+", text.lower())


def bm25_index(docs):
    if "bm25" not in _CACHE:
        from rank_bm25 import BM25Okapi
        _CACHE["bm25"] = (BM25Okapi([tokenize(d["indexed"]) for d in docs]), [d["doc_id"] for d in docs])
    return _CACHE["bm25"]


def bm25_search(query, docs, k=TOP_K):
    """[(doc_id, BM25 score)] best first, only documents with a positive score."""
    bm, ids = bm25_index(docs)
    scores = bm.get_scores(tokenize(query))
    order = sorted(range(len(ids)), key=lambda j: (-scores[j], j))
    return [(ids[j], float(scores[j])) for j in order if scores[j] > 0][:k]


# ---------------------------------------------------------------- hybrid and re-ranked
def rrf_fuse(dense, sparse, k=RRF_K, top=TOP_K):
    """Reciprocal rank fusion: score = 1/(k + dense rank) + 1/(k + BM25 rank), a list adding 0 if it misses the doc."""
    scores = {}
    for ranking in (dense, sparse):
        for rank, (doc_id, _) in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda t: -t[1])[:top]


def hybrid_search(query, docs):
    return rrf_fuse(dense_search(query, TOP_K), bm25_search(query, docs, TOP_K))


def rerank_search(query, docs):
    """Hybrid top 10 re-ordered by the cross-encoder's relevance score."""
    by_id = {d["doc_id"]: d["indexed"] for d in docs}
    cands = [doc_id for doc_id, _ in hybrid_search(query, docs)]
    scores = reranker().predict([(query, by_id[c]) for c in cands])
    order = np.argsort(-np.asarray(scores), kind="stable")
    return [(cands[j], float(scores[j])) for j in order]