from sentence_transformers import CrossEncoder

# Load cross-encoder model
model = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)


def rerank(query, documents, top_k=3):

    # Create question-document pairs
    pairs = [
        [query, doc["content"]]
        for doc in documents
    ]

    # Calculate relevance scores
    scores = model.predict(pairs)

    # Attach scores to documents
    results = []

    for doc, score in zip(documents, scores):
        results.append({
            "content": doc["content"],
            "source": doc["source"],
            "page": doc["page"],
            "rerank_score": float(score)
        })

    # Highest score first
    results.sort(
        key=lambda x: x["rerank_score"],
        reverse=True
    )

    return results[:top_k]