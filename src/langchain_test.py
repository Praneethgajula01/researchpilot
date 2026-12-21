
import langchain
import langchain_core
import langchain_text_splitters
import langchain_huggingface

print("LangChain installed successfully!")

print("LangChain version:", langchain.__version__)
print("Core version:", langchain_core.__version__)

# Import a LangChain Document
from langchain_core.documents import Document

document = Document(
    page_content="RAG combines retrieval and generation.",
    metadata={
        "source": "rag_paper.pdf",
        "page": 1
    }
)

print("\nDocument content:")
print(document.page_content)

print("\nDocument metadata:")
print(document.metadata)
