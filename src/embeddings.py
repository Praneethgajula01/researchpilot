
from sentence_transformers import SentenceTransformer

# Load a free embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

def get_embedding(text):

    embedding = model.encode(text)

    return embedding.tolist()


# Test
text = "Retrieval Generation"

vector = get_embedding(text)

print("Embedding:", vector)
print("Dimensions:", len(vector))
