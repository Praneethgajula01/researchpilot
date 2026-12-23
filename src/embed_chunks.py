from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings

# 1. Load PDF files
pdf_folder = Path("data/raw")
pdf_files = list(pdf_folder.glob("*.pdf"))

# 2. Create splitter
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

all_chunks = []

# 3. Extract and split PDFs
for pdf_file in pdf_files:

    loader = PyPDFLoader(str(pdf_file))
    documents = loader.load()

    chunks = splitter.split_documents(documents)

    all_chunks.extend(chunks)

# 4. Load embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# 5. Extract text from chunks
texts = [chunk.page_content for chunk in all_chunks]

# 6. Generate vectors
vectors = embeddings.embed_documents(texts)

# 7. Display results
print("Total chunks:", len(all_chunks))
print("Total vectors:", len(vectors))
print("Vector dimensions:", len(vectors[0]) if vectors else 0)

if vectors:
    print("\nFirst chunk:")
    print(all_chunks[0].page_content)

    print("\nFirst chunk metadata:")
    print(all_chunks[0].metadata)