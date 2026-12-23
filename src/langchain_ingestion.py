from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

pdf_folder=Path("data/raw")
pdf_files=list(pdf_folder.glob("*.pdf"))


splitter=RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

all_chunks=[]

for pdf_file in pdf_files:
    print("loading: ", pdf_file.name)

    loader=PyPDFLoader(str(pdf_file))

    documents=loader.load()

    chunks=splitter.split_documents(documents)

    all_chunks.extend(chunks)

print("\n Total chunks:", len(all_chunks))

for chunk in all_chunks[:3]:
    print("\n Context:", chunk.page_content[:200])
    print("\n metadata: ", chunk.metadata)