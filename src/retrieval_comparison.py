
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
import numpy as np

# ---------------------------------
# 1. SAMPLE DOCUMENTS
# ---------------------------------

documents = [
    "BERT is a transformer model used for language understanding.",
    "RAG combines information retrieval with text generation.",
    "Neural networks learn patterns from training data.",
    "BM25 is a keyword-based search algorithm.",
    "Language models understand and generate human language."
]

query = "How do machines understand human language?"


# ---------------------------------
# 2. SPARSE RETRIEVAL - BM25
# ---------------------------------

tokenized_docs = [
    doc.lower().split()
    for doc in documents
]

bm25 = BM25Okapi(tokenized_docs)

tokenized_query = query.lower().split()

sparse_scores = bm25.get_scores(tokenized_query)

sparse_ranking = np.argsort(sparse_scores)[::-1]


# ---------------------------------
# 3. DENSE RETRIEVAL
# ---------------------------------

model = SentenceTransformer("all-MiniLM-L6-v2")

document_vectors = model.encode(documents)

query_vector = model.encode(query)

dense_scores = []

for vector in document_vectors:

    similarity = np.dot(query_vector, vector) / (
        np.linalg.norm(query_vector) *
        np.linalg.norm(vector)
    )

    dense_scores.append(similarity)

dense_scores = np.array(dense_scores)

dense_ranking = np.argsort(dense_scores)[::-1]


# ---------------------------------
# 4. DISPLAY SPARSE RESULTS
# ---------------------------------

print("\nSPARSE RETRIEVAL - BM25")

for index in sparse_ranking[:3]:

    print(documents[index])
    print("Score:", round(float(sparse_scores[index]), 4))
    print()


# ---------------------------------
# 5. DISPLAY DENSE RESULTS
# ---------------------------------

print("\nDENSE RETRIEVAL")

for index in dense_ranking[:3]:

    print(documents[index])
    print("Score:", round(float(dense_scores[index]), 4))
    print()
