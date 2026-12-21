
import sqlite3
import json
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder


# ------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------

DB_PATH = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "researchpilot.db"
)

# Bi-Encoder: converts text into embeddings
embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

# Cross-Encoder: reranks question-document pairs
reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)


# ------------------------------------------------
# 2. TEXT TOKENIZATION FOR BM25
# ------------------------------------------------

def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())


# ------------------------------------------------
# 3. COSINE SIMILARITY
# ------------------------------------------------

def cosine_similarity(a, b):

    a = np.array(a)
    b = np.array(b)

    denominator = (
        np.linalg.norm(a) * np.linalg.norm(b)
    )

    if denominator == 0:
        return 0.0

    return float(np.dot(a, b) / denominator)


# ------------------------------------------------
# 4. LOAD CHUNKS FROM SQLITE
# ------------------------------------------------

def load_chunks(source=None, page=None):

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    sql = """
        SELECT id, content, embedding,
               source, page, chunk_id
        FROM chunks
        WHERE 1 = 1
    """

    params = []

    if source is not None:
        sql += " AND source = ?"
        params.append(source)

    if page is not None:
        sql += " AND page = ?"
        params.append(page)

    cursor.execute(sql, params)
    rows = cursor.fetchall()

    conn.close()

    documents = []

    for row in rows:

        documents.append({
            "id": row[0],
            "content": row[1],
            "embedding": json.loads(row[2]),
            "source": row[3],
            "page": row[4],
            "chunk_id": row[5]
        })

    return documents


# ------------------------------------------------
# 5. BM25 RETRIEVAL
# ------------------------------------------------

def bm25_retrieve(query, documents, top_k=30):

    tokenized_docs = [
        tokenize(doc["content"])
        for doc in documents
    ]

    bm25 = BM25Okapi(tokenized_docs)

    query_tokens = tokenize(query)

    scores = bm25.get_scores(query_tokens)

    ranked_indices = np.argsort(scores)[::-1]

    results = []

    for index in ranked_indices[:top_k]:

        if scores[index] <= 0:
            continue

        results.append(documents[index])

    return results


# ------------------------------------------------
# 6. DENSE RETRIEVAL
# ------------------------------------------------

def dense_retrieve(query, documents, top_k=30):

    query_vector = embedding_model.encode(
        query
    ).tolist()

    scored_documents = []

    for doc in documents:

        score = cosine_similarity(
            query_vector,
            doc["embedding"]
        )

        scored_documents.append(
            (doc, score)
        )

    scored_documents.sort(
        key=lambda x: x[1],
        reverse=True
    )

    return [
        doc for doc, score
        in scored_documents[:top_k]
    ]


# ------------------------------------------------
# 7. RECIPROCAL RANK FUSION
# ------------------------------------------------

def reciprocal_rank_fusion(
    rankings,
    k=60
):

    rrf_scores = {}
    document_lookup = {}

    for ranking in rankings:

        for rank, doc in enumerate(
            ranking, start=1
        ):

            doc_id = doc["id"]

            document_lookup[doc_id] = doc

            rrf_scores[doc_id] = (
                rrf_scores.get(doc_id, 0)
                + 1 / (k + rank)
            )

    sorted_ids = sorted(
        rrf_scores,
        key=rrf_scores.get,
        reverse=True
    )

    return [
        document_lookup[doc_id]
        for doc_id in sorted_ids
    ]


# ------------------------------------------------
# 8. CROSS-ENCODER RERANKING
# ------------------------------------------------

def cross_encoder_rerank(
    query,
    documents,
    top_k=5
):

    pairs = [
        [query, doc["content"]]
        for doc in documents
    ]

    scores = reranker.predict(pairs)

    results = []

    for doc, score in zip(documents, scores):

        results.append({
            **doc,
            "rerank_score": float(score)
        })

    results.sort(
        key=lambda x: x["rerank_score"],
        reverse=True
    )

    return results[:top_k]


# ------------------------------------------------
# 9. COMPLETE RETRIEVAL PIPELINE
# ------------------------------------------------

def advanced_search(
    query,
    top_k=5,
    candidate_k=30,
    source=None,
    page=None
):

    # Load documents, optionally applying metadata filters
    documents = load_chunks(
        source=source,
        page=page
    )

    if not documents:
        return []

    # Stage 1: BM25 keyword search
    bm25_results = bm25_retrieve(
        query,
        documents,
        candidate_k
    )

    # Stage 2: Dense semantic search
    dense_results = dense_retrieve(
        query,
        documents,
        candidate_k
    )

    # Stage 3: Combine rankings with RRF
    fused_results = reciprocal_rank_fusion(
        [bm25_results, dense_results]
    )

    # Stage 4: Cross-Encoder reranking
    final_results = cross_encoder_rerank(
        query,
        fused_results[:candidate_k],
        top_k
    )

    return final_results


# ------------------------------------------------
# 10. TEST THE PIPELINE
# ------------------------------------------------

if __name__ == "__main__":

    question = input(
        "Ask ResearchPilot: "
    )

    results = advanced_search(
        question,
        top_k=5,
        candidate_k=30
    )

    print("\nFINAL SEARCH RESULTS")

    for i, result in enumerate(results, start=1):

        print(f"\nResult {i}")
        print("Source:", result["source"])
        print("Page:", result["page"])
        print(
            "Rerank score:",
            result["rerank_score"]
        )
        print("Content:", result["content"])
