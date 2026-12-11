"""Part D task 3: compare four retrievers on the 16 golden questions (rank table, Hit Rate at 3, MRR, failures).

Run from the repository root (after scripts/partD_build_index.py):  PYTHONPATH=. python scripts/partD_retrieval_eval.py
Writes the 'retrieval' section of reports/partD_support_assistant.md.
"""
import re

import pandas as pd

from app.partd import ORDER, REPORT, TITLE
from app.retrieval import (EMBED_MODEL, RERANK_MODEL, RRF_K, bm25_search, dense_search, hybrid_search,
                           load_corpus, load_golden, rerank_search, tokenize)
from src.reporting import Report, write_section

docs = load_corpus()
golden = load_golden()
RETRIEVERS = {
    "dense": lambda q: dense_search(q),
    "BM25": lambda q: bm25_search(q, docs),
    "hybrid (RRF)": lambda q: hybrid_search(q, docs),
    "hybrid + cross-encoder": lambda q: rerank_search(q, docs),
}

rows, lists = [], {}
for n, g in enumerate(golden, start=1):
    row = {"#": n, "question": g["question"], "expected": g["expected_doc_id"]}
    for name, fn in RETRIEVERS.items():
        ranked = [doc_id for doc_id, _ in fn(g["question"])][:10]
        lists[(n, name)] = ranked
        row[name] = ranked.index(g["expected_doc_id"]) + 1 if g["expected_doc_id"] in ranked else "miss"
    rows.append(row)
table = pd.DataFrame(rows)

summary = []
for name in RETRIEVERS:
    ranks = table[name]
    hits3 = sum(1 for r in ranks if r != "miss" and r <= 3)
    mrr = sum(0.0 if r == "miss" else 1.0 / r for r in ranks) / len(ranks)
    summary.append({"retriever": name, "Hit Rate at 3": hits3 / len(ranks), "hits in top 3": f"{hits3}/16",
                    "MRR": mrr, "misses (not in top 10)": int((ranks == "miss").sum())})
summary = pd.DataFrame(summary)
print(table[["#", "expected"] + list(RETRIEVERS)].to_string(index=False))
print(summary.to_string(index=False))

# ---------------------------------------------------------------- failure analyses
def worst(r):
    return 99 if r == "miss" else r


bad = table[[any(worst(r) > 3 for r in row[list(RETRIEVERS)]) for _, row in table.iterrows()]]
if len(bad) < 2:
    bad = table.assign(_w=table[list(RETRIEVERS)].apply(lambda r: max(worst(x) for x in r), axis=1)) \
        .sort_values("_w", ascending=False).head(2)
corpus_tokens = {d["doc_id"]: set(tokenize(d["indexed"])) for d in docs}
by_id = {d["doc_id"]: d for d in docs}
analyses = []
for _, row in bad.iterrows():
    q, exp = row["question"], row["expected"]
    q_tokens = set(tokenize(q))
    shared = sorted(q_tokens & corpus_tokens[exp] - {"the", "a", "an", "is", "to", "of", "for", "my", "i", "do",
                                                     "on", "in", "can", "be", "what", "which", "does", "say"})
    has_id = bool(re.search(r"\b(ZPOL-[A-Z]{2}-\d{2}|ZF-\d+)\b", q))
    ranks = ", ".join(f"{name} {row[name]}" for name in RETRIEVERS)
    fixed_by = [name for name in RETRIEVERS if worst(row[name]) <= 3]
    top_dense = lists[(row["#"], "dense")][0]
    dense_bad, bm25_bad = worst(row["dense"]) > 3, worst(row["BM25"]) > 3
    if dense_bad and not bm25_bad:
        what = "an identifier" if has_id else "exact words"
        cause = (f"**missing exact term** (dense fails, BM25 succeeds). The question contains {what} that also "
                 f"appear{'s' if has_id else ''} in the policy ({', '.join(shared) or 'none'}); BM25 rewards those exact tokens, but the "
                 f"embedding turns the whole sentence into one meaning vector in which "
                 f"{'a code like this carries almost no meaning' if has_id else 'they are diluted'}, so dense "
                 f"retrieval prefers {top_dense}.")
    elif bm25_bad and not dense_bad:
        cause = (f"**vocabulary mismatch** (BM25 fails, dense succeeds). The customer's words differ from the "
                 f"policy's (`{by_id[exp]['text'][:60]}...`); shared content words: {', '.join(shared) or 'none'}. "
                 f"Keyword matching cannot bridge synonyms, while the embedding captures the meaning.")
    else:
        cause = (f"**vocabulary mismatch** (both base retrievers struggle). The question's wording "
                 f"(shared content words: {', '.join(shared) or 'none'}) is far from the policy's "
                 f"(`{by_id[exp]['text'][:60]}...`), and other policies look as close.")
    fix = (f"Fixed (rank 3 or better) by: {', '.join(fixed_by)}." if fixed_by else
           "**No retriever fixes it** - a query rewrite (the language model restates the question in policy "
           "vocabulary) or an alias list mapping customer words to policy terms would.")
    analyses.append(f"- **Q{row['#']}** \"{q}\" -> expected {exp}; ranks: {ranks}. Cause: {cause} {fix}")

rep = Report("retrieval")
rep.h("3. Retrieval strategies and measurement (task 3)")
rep.p(f"Four retrievers over the 18 indexed strings, each returning a top 10: (a) **dense** - cosine similarity from "
      f"the Chroma collection ({EMBED_MODEL}); (b) **BM25** (`rank_bm25.BM25Okapi`: term frequency, inverse document "
      f"frequency and length normalisation) over tokens from `re.findall(r\"[a-z0-9]+\", text.lower())`, so "
      f"`ZPOL-GC-04` becomes `zpol`, `gc`, `04`, returning only documents with a positive score; (c) **hybrid** - "
      f"reciprocal rank fusion of the dense and BM25 top 10, score = 1/({RRF_K} + dense rank) + 1/({RRF_K} + BM25 "
      f"rank); (d) the hybrid top 10 **re-ordered by a cross-encoder** ({RERANK_MODEL}).")
rep.p("**Rank of the expected document for each golden question** (\"miss\" = not in the top 10):")
rep.table(table)
rep.p("**Hit Rate at 3 and Mean Reciprocal Rank** (1/rank, 0 for a miss), computed from the table above:")
rep.table(summary)
rep.p("**Failure analyses** (questions where a retriever places the expected document outside the top 3):")
rep.p("\n".join(analyses))
write_section(REPORT, "retrieval", rep.body(), TITLE, ORDER)
print(f"Retrieval section written to {REPORT}")