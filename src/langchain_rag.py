
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from langchain_openai import ChatOpenAI
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

from langchain_classic.retrievers import ParentDocumentRetriever
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.storage import InMemoryStore




# ==========================================
# CONFIGURATION
# ==========================================

PDF_FOLDER = Path("data/raw")

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
TOP_K = 3

USE_CONTEXTUAL_RETRIEVAL = False


# ==========================================
# STEP 1: CONNECT TO LOCAL LLM
# ==========================================

llm = ChatOpenAI(
    base_url="http://127.0.0.1:1234/v1",
    api_key="lm-studio",
    model="qwen2.5-coder-1.5b-instruct",
    temperature=0
)


# ==========================================
# STEP 2: LOAD ALL PDF DOCUMENTS
# ==========================================

print("\nLoading research papers...")

all_documents = []

pdf_files = list(PDF_FOLDER.glob("*.pdf"))

if not pdf_files:
    raise FileNotFoundError(
        f"No PDF files found in {PDF_FOLDER.resolve()}"
    )

for pdf_file in pdf_files:

    print(f"Loading: {pdf_file.name}")

    loader = PyPDFLoader(str(pdf_file))
    documents = loader.load()

    # Preserve the actual filename
    for doc in documents:
        doc.metadata["source"] = pdf_file.name

    all_documents.extend(documents)

print("Total pages loaded:", len(all_documents))


# ==========================================
# STEP 3: SPLIT DOCUMENTS INTO CHUNKS
# ==========================================

print("\nSplitting documents...")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP
)

chunks = splitter.split_documents(all_documents)

print("Total chunks created:", len(chunks))

# Smaller chunks used for searching
child_splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=30
)

# Larger parent sections
parent_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=100
)



# ==========================================
# STEP 4: CREATE EMBEDDING MODEL
# ==========================================

print("\nLoading embedding model...")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# ==========================================
# STEP 5: CONTEXTUAL RETRIEVAL
# ==========================================

def contextualize_chunk(chunk, llm, page_text):

    prompt = f"""
You are preparing a research paper chunk for retrieval.

Read the page and the selected chunk.

Write a short description explaining the chunk's
topic and relevant context from the page.

Rules:
- Use only information supported by the page.
- Do not invent authors, results, datasets or methods.
- Keep the original meaning unchanged.
- Return only the contextual description.
- If there is insufficient context, say so briefly.

PAGE:
{page_text[:4000]}

SELECTED CHUNK:
{chunk.page_content}
"""

    response = llm.invoke(prompt)

    contextual_text = (
        response.content.strip()
        + "\n\n"
        + chunk.page_content
    )

    return Document(
        page_content=contextual_text,
        metadata=chunk.metadata.copy()
    )


# Generate a lookup for each PDF page
page_texts = {}

for doc in all_documents:

    key = (
        doc.metadata["source"],
        doc.metadata["page"]
    )

    page_texts[key] = doc.page_content


contextual_chunks = []

if USE_CONTEXTUAL_RETRIEVAL:

    print("\nGenerating contextual descriptions...")

    for i, chunk in enumerate(chunks):

        key = (
            chunk.metadata["source"],
            chunk.metadata["page"]
        )

        page_text = page_texts[key]

        contextual_chunk = contextualize_chunk(
            chunk,
            llm,
            page_text
        )

        contextual_chunks.append(contextual_chunk)

        print(
            f"Contextualized chunk {i + 1}/{len(chunks)}"
        )

else:
    contextual_chunks = chunks


# ==========================================
# STEP 6: STORE CHUNKS IN FAISS
# ==========================================

print("\nCreating FAISS vector store...")

vectorstore = FAISS.from_documents(
    contextual_chunks,
    embeddings
)

print("Vector store created successfully!")


# ==========================================
# STEP 7: CREATE RETRIEVER
# ==========================================

retriever = vectorstore.as_retriever(
    search_kwargs={"k": TOP_K}
)


# ==========================================
# STEP 8: CREATE PROMPT TEMPLATE
# ==========================================

prompt = ChatPromptTemplate.from_template("""
You are ResearchPilot, a research paper assistant.

Answer the question using only the provided context.

Instructions:
1. Give a clear and accurate answer.
2. Do not invent information.
3. If the answer is unavailable, say so.
4. Mention the source filename and page number
   when using information from a paper.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
""")


# ==========================================
# STEP 9: FORMAT RETRIEVED DOCUMENTS
# ==========================================

def format_docs(docs):

    formatted = []

    for doc in docs:

        source = doc.metadata.get("source", "Unknown")

        # PyPDFLoader page numbers are zero-indexed
        page = doc.metadata.get("page", 0) + 1

        formatted.append(
            f"""
Source: {source}
Page: {page}

Content:
{doc.page_content}
"""
        )

    return "\n\n".join(formatted)


# ==========================================
# STEP 10: BUILD COMPLETE RAG CHAIN
# ==========================================

rag_chain = (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough()
    }
    | prompt
    | llm
    | StrOutputParser()
)


# ==========================================
# STEP 11: ASK QUESTIONS
# ==========================================

print("\n================================")
print("       RESEARCHPILOT")
print("================================")

while True:

    question = input(
        "\nAsk a question (type exit to stop): "
    ).strip()

    if question.lower() == "exit":
        print("ResearchPilot closed.")
        break

    if not question:
        continue

    print("\nSearching research papers...")

    answer = rag_chain.invoke(question)

    print("\nANSWER:")
    print(answer)

    # Display retrieved source references
    retrieved_docs = retriever.invoke(question)

    print("\nSOURCES USED:")

    for doc in retrieved_docs:

        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", 0) + 1

        print(f"- {source}, Page {page}")
