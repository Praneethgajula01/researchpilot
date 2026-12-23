from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# 1. Create sample documents
documents = [
    Document(
        page_content="RAG combines retrieval and generation.",
        metadata={"source": "paper1.pdf", "page": 1}
    ),
    Document(
        page_content="Embeddings convert text into numerical vectors.",
        metadata={"source": "paper1.pdf", "page": 2}
    ),
    Document(
        page_content="Transformers use attention mechanisms.",
        metadata={"source": "paper2.pdf", "page": 3}
    )
]

embeddings=HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


vectorstore=FAISS.from_documents(
    documents,
    embeddings
)

results=vectorstore.similarity_search(
    "what are embeddings?",
    k=2
)

for result in results:
    print("\nText:", result.page_content)
    print("Metadata:", result.metadata)