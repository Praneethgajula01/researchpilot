
from pathlib import Path

# PDF loading
from langchain_community.document_loaders import PyPDFLoader

# Chunking
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Embeddings
from langchain_huggingface import HuggingFaceEmbeddings

# Vector database
from langchain_community.vectorstores import FAISS

# Local LLM
from langchain_openai import ChatOpenAI

# Prompt and chain components
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser


# ----------------------------------
# 1. CONFIGURATION
# ----------------------------------

PDF_FOLDER = Path("data/raw")

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
TOP_K = 4


# ----------------------------------
# 2. LOAD PDF DOCUMENTS
# ----------------------------------

print("Loading research papers...")

pdf_files = list(PDF_FOLDER.glob("*.pdf"))

if not pdf_files:
    raise FileNotFoundError("No PDF files found in data/raw")

documents = []

for pdf_file in pdf_files:

    loader = PyPDFLoader(str(pdf_file))

    pages = loader.load()

    for page in pages:
        page.metadata["source"] = pdf_file.name

    documents.extend(pages)

print("Total pages loaded:", len(documents))


# ----------------------------------
# 3. SPLIT DOCUMENTS INTO CHUNKS
# ----------------------------------

print("Splitting documents...")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP
)

chunks = splitter.split_documents(documents)

print("Total chunks:", len(chunks))


# ----------------------------------
# 4. CREATE EMBEDDINGS
# ----------------------------------

print("Loading embedding model...")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# ----------------------------------
# 5. CREATE FAISS VECTOR STORE
# ----------------------------------

print("Creating FAISS vector store...")

vectorstore = FAISS.from_documents(
    chunks,
    embeddings
)

retriever = vectorstore.as_retriever(
    search_kwargs={"k": TOP_K}
)


# ----------------------------------
# 6. CONNECT LOCAL LLM
# ----------------------------------

llm = ChatOpenAI(
    base_url="http://127.0.0.1:1234/v1",
    api_key="lm-studio",
    model="qwen2.5-coder-1.5b-instruct",
    temperature=0
)


# ----------------------------------
# 7. CREATE PROMPT
# ----------------------------------

prompt = ChatPromptTemplate.from_template("""
You are ResearchPilot, a research paper assistant.

Answer the user's question using ONLY the supplied context.

Rules:
- Do not invent information.
- If the answer is unavailable, say so.
- Use technical terminology correctly.
- Mention the source paper and page when possible.

Context:
{context}

Question:
{question}

Answer:
""")


# ----------------------------------
# 8. FORMAT RETRIEVED DOCUMENTS
# ----------------------------------

def format_docs(docs):

    formatted = []

    for doc in docs:

        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", 0) + 1

        text = f"""
Source: {source}
Page: {page}

Content:
{doc.page_content}
"""

        formatted.append(text)

    return "\n\n".join(formatted)


# ----------------------------------
# 9. BUILD RAG CHAIN USING LCEL
# ----------------------------------

rag_chain = (

    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough()
    }

    | prompt
    | llm
    | StrOutputParser()

)


# ----------------------------------
# 10. ASK QUESTIONS
# ----------------------------------

print("\nResearchPilot is ready!")

while True:

    question = input("\nAsk a question (or type exit): ")

    if question.lower() == "exit":
        break

    answer = rag_chain.invoke(question)

    print("\nANSWER:\n")
    print(answer)

    print("\nSOURCES:\n")

    source_docs = retriever.invoke(question)

    for doc in source_docs:

        print(
            doc.metadata.get("source"),
            "| Page:",
            doc.metadata.get("page", 0) + 1
        )
