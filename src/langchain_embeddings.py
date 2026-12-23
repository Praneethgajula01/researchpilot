from langchain_huggingface import HuggingFaceEmbeddings

# Load embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Convert document text into vectors
texts = [
    "RAG combines retrieval and generation.",
    "Embeddings represent text as numerical vectors.",
    "Machine learning uses data to learn patterns."
]

vectors = embeddings.embed_documents(texts)

# Display results
print("Number of vectors:", len(vectors))

print("Dimensions:", len(vectors[0]))

print("\nFirst vector:")
print(vectors[0])