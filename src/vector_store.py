
import sqlite3
import json
import math

from sentence_transformers import SentenceTransformer

DB_PATH = "data/researchpilot.db"

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")


def get_connection():
    return sqlite3.connect(DB_PATH)


def create_table():
    conn = get_connection()

    conn.execute("""
        CREATE TABLE IF NOT EXISTS chunks (
            id TEXT PRIMARY KEY,
            content TEXT,
            embedding TEXT,
            source TEXT,
            page INTEGER,
            chunk_id INTEGER
        )
    """)

    conn.commit()
    conn.close()


def store_chunks(chunks):
    # Remove empty chunks
    chunks = [
        chunk for chunk in chunks
        if chunk["page_content"].strip()
    ]

    if not chunks:
        print("No chunks to store.")
        return

    # Extract text from all chunks
    texts = [
        chunk["page_content"]
        for chunk in chunks
    ]

    # Generate embeddings in a batch
    embeddings = model.encode(texts).tolist()

    conn = get_connection()

    for chunk, embedding in zip(chunks, embeddings):

        metadata = chunk["metadata"]

        unique_id = (
            f"{metadata['source']}_"
            f"page{metadata['page']}_"
            f"chunk{metadata['chunk_id']}"
        )

        conn.execute("""
            INSERT OR REPLACE INTO chunks
            (id, content, embedding, source, page, chunk_id)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            unique_id,
            chunk["page_content"],
            json.dumps(embedding),
            metadata["source"],
            metadata["page"],
            metadata["chunk_id"]
        ))

    conn.commit()
    conn.close()

    print(f"Successfully stored {len(chunks)} chunks!")


def cosine_similarity(a, b):
    dot = sum(x * y for x, y in zip(a, b))

    mag_a = math.sqrt(sum(x * x for x in a))
    mag_b = math.sqrt(sum(y * y for y in b))

    if mag_a == 0 or mag_b == 0:
        return 0.0

    return dot / (mag_a * mag_b)


def search(query, top_k=3):

    query_embedding = model.encode(query).tolist()

    conn = get_connection()

    rows = conn.execute("""
        SELECT id, content, embedding, source, page
        FROM chunks
    """).fetchall()

    conn.close()

    results = []

    for row in rows:

        stored_embedding = json.loads(row[2])

        score = cosine_similarity(
            query_embedding,
            stored_embedding
        )

        results.append({
            "id": row[0],
            "content": row[1],
            "source": row[3],
            "page": row[4],
            "similarity": score
        })

    results.sort(
        key=lambda item: item["similarity"],
        reverse=True
    )

    return results[:top_k]
