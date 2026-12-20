
from pathlib import Path

from loader import load_pdf
from cleaner import clean_text
from chunker import chunk_text

from vector_store import (
    create_table,
    store_chunks,
    search
)


# ----------------------------------
# 1. FIND ALL PDF FILES
# ----------------------------------

pdf_folder = Path("data/raw")

pdf_files = list(pdf_folder.glob("*.pdf"))

if not pdf_files:
    print("No PDF files found in data/raw/")
    raise SystemExit


# ----------------------------------
# 2. LOAD AND PROCESS ALL PDFs
# ----------------------------------

all_chunks = []

for pdf_path in pdf_files:

    print(f"\nProcessing: {pdf_path.name}")

    documents = load_pdf(str(pdf_path))

    for document in documents:

        # Clean page text
        text = clean_text(
            document["page_content"]
        )

        if not text:
            continue

        # Split page into chunks
        chunks = chunk_text(
            text,
            chunk_size=500,
            overlap=50
        )

        # Preserve metadata
        for i, chunk in enumerate(chunks):

            all_chunks.append({
                "page_content": chunk,
                "metadata": {
                    "source": pdf_path.name,
                    "page": document["metadata"]["page"],
                    "chunk_id": i
                }
            })


# ----------------------------------
# 3. STORE IN SQLITE
# ----------------------------------

create_table()

store_chunks(all_chunks)

print("\nTotal chunks processed:", len(all_chunks))


# ----------------------------------
# 4. ASK A QUESTION
# ----------------------------------

question = input(
    "\nAsk something about your research papers: "
)

results = search(question, top_k=3)


# ----------------------------------
# 5. DISPLAY RETRIEVED RESULTS
# ----------------------------------

print("\nRETRIEVED RESULTS")

for i, result in enumerate(results):

    print(f"\nResult {i + 1}")

    print("Paper:", result["source"])
    print("Page:", result["page"])

    print(
        "Similarity:",
        round(result["similarity"], 4)
    )

    print("Content:")
    print(result["content"])
    print("-" * 50)
