from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

doc=Document(
    page_content="""
    Introduction

    RAG combines retrieval and generation.

    Methodology

    The system retrieves relevant documents
    and generates answers using an LLM.

    Conclusion

    RAG improves knowledge-intensive tasks.
    """,
    metadata={
        "source": "rag_paper.pdf",
        "page": 1
    }
)

splitter=RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=20
)

chunks=splitter.split_documents([doc])

for i, chunk in enumerate(chunks):
    print(f"\n chunk {i+1}:")
    print(chunk.page_content)
    print("Metadata: ", chunk.metadata)