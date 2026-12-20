
from rank_bm25 import BM25Okapi

# Our sample research paper chunks
documents = [
    "RAG combines retrieval with text generation.",
    "BERT is a transformer based language model.",
    "Neural networks learn patterns from training data.",
    "BM25 is a keyword based information retrieval algorithm.",
    "Transformers use self attention mechanisms."
]

# Convert documents into word lists
tokenized_docs = [
    doc.lower().split()
    for doc in documents
]

# Create BM25 model
bm25 = BM25Okapi(tokenized_docs)

# User query
query = "transformer self attention"

# Tokenize query
tokenized_query = query.lower().split()

# Calculate BM25 scores
scores = bm25.get_scores(tokenized_query)

# Rank documents
ranked_indices = scores.argsort()[::-1]

# Display top 3
for index in ranked_indices[:3]:

    print("Document:", documents[index])
    print("BM25 Score:", round(scores[index], 4))
    print()
