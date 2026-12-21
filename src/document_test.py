from langchain_core.documents import Document

# Create a document
doc = Document(
    page_content="RAG combines retrieval and generation.",
    metadata={
        "source": "rag_paper.pdf",
        "page": 1
    }
)

# Print document content
print(doc.page_content)

# Print document metadata
print(doc.metadata)