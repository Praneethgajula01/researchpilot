from langchain_community.document_loaders import PyPDFLoader

# PDF location
file_path = "data/raw/rag_paper.pdf"

# Create loader
loader = PyPDFLoader(file_path)

# Load PDF pages
documents = loader.load()

# Display number of pages
print("Total pages:", len(documents))

# Display first page
print("\nFirst page content:")
print(documents[0].page_content)

# Display first page metadata
print("\nMetadata:")
print(documents[0].metadata)