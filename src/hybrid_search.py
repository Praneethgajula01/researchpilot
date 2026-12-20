
import sqlite3
import json
import re
import numpy as np

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


# --------------------------------
# 1. CONFIGURATION
# --------------------------------

DB_PATH = "data/researchpilot.db"

model = SentenceTransformer("all-MiniLM-L6-v2")


# --------------------------------
# 2. LOAD DOCUMENTS FROM SQLITE
# --------------------------------

def load_documents():

    conn = sqlite3.connect(DB_PATH)

    rows = conn.execute("""
        SELECT id, content, embedding, source, page
        FROM chunks
    """).fetchall()

    conn.close()

    documents = []

    for row in rows:

        documents.append({
            "id": row[0],
            "content": row[1],
            "embedding": json.loads(row[2]),
            "source": row[3],
            "page": row[4]
        })

    return documents


# --------------------------------
# 3. TOKENIZATION FOR BM25
# --------------------------------

def tokenize(text):

    return re.findall(r"\b\w+\b", text.lower())


# --------------------------------
# 4. NORMALIZE SCORES
# --------------------------------

def normalize(scores):

    scores = np.array(scores, dtype=float)

    min_score = np.min(scores)
    max_score = np.max(scores)

    if max_score == min_score:
        return np.zeros_like(scores)

    return (
        (scores - min_score) /
        (max_score - min_score)
    )


# --------------------------------
# 5. HYBRID SEARCH
# --------------------------------

def hybrid_search(query, top_k=5, alpha=0.4):

    documents = load_documents()

    if not documents:
        return []

    # Extract text
    texts = [
        doc["content"]
        for doc in documents
    ]

    # ----- SPARSE SEARCH -----

    tokenized_docs = [
        tokenize(text)
        for text in texts
    ]

    bm25 = BM25Okapi(tokenized_docs)

    query_tokens = tokenize(query)

    sparse_scores = bm25.get_scores(query_tokens)


    # ----- DENSE SEARCH -----

    query_vector = model.encode(query)

    dense_scores = []

    for doc in documents:

        doc_vector = np.array(doc["embedding"])

        similarity = np.dot(
            query_vector,
            doc_vector
        ) / (
            np.linalg.norm(query_vector) *
            np.linalg.norm(doc_vector)
        )

        dense_scores.append(similarity)


    # ----- SCORE NORMALIZATION -----

    sparse_normalized = normalize(sparse_scores)

    dense_normalized = normalize(dense_scores)


    # ----- COMBINE SCORES -----

    hybrid_scores = (
        alpha * sparse_normalized
        +
        (1 - alpha) * dense_normalized
    )


    # ----- RANK RESULTS -----

    ranked_indices = np.argsort(
        hybrid_scores
    )[::-1]

    results = []

    for index in ranked_indices[:top_k]:

        result = documents[index].copy()

        result["bm25_score"] = float(
            sparse_scores[index]
        )

        result["dense_score"] = float(
            dense_scores[index]
        )

        result["hybrid_score"] = float(
            hybrid_scores[index]
        )

        results.append(result)

    return results


# --------------------------------
# 6. TEST HYBRID SEARCH
# --------------------------------

if __name__ == "__main__":

    question = input("Ask your research question: ")

    results = hybrid_search(question, top_k=5)

    print("\nHYBRID SEARCH RESULTS")

    for i, result in enumerate(results):

        print(f"\nResult {i + 1}")

        print("Paper:", result["source"])
        print("Page:", result["page"])

        print("BM25:", round(result["bm25_score"], 4))
        print("Dense:", round(result["dense_score"], 4))
        print("Hybrid:", round(result["hybrid_score"], 4))

        print("\nContent:")
        print(result["content"])

        print("-" * 60)
