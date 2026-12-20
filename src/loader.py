from pypdf import PdfReader

def load_pdf(file_path):

    reader = PdfReader(file_path)

    documents = []

    for page_number, page in enumerate(reader.pages):

        text = page.extract_text() or ""

        document = {
            "page_content": text,
            "metadata": {
                "source": file_path,
                "page": page_number + 1
            }
        }

        documents.append(document)

    return documents