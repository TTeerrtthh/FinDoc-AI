from pathlib import Path
from io import BytesIO

from pypdf import PdfReader

def read_text_file(file_path):
    with open(file_path, "r", encoding="utf-8") as file:
        text = file.read()

    document = {
        "source": Path(file_path).name,
        "page": 1,
        "text": text
    }

    return [document]

def read_pdf_file(file_path):
    reader = PdfReader(file_path)

    documents = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        document = {
            "source": Path(file_path).name,
            "page": page_number,
            "text": text
        }

        documents.append(document)

    return documents

def load_document(file_path):
    if file_path.lower().endswith(".txt"):
        return read_text_file(file_path)

    elif file_path.lower().endswith(".pdf"):
        return read_pdf_file(file_path)

    else:
        raise ValueError("Unsupported file format")

def load_documents(folder_path):
    folder = Path(folder_path)

    documents = []

    for file in sorted(folder.iterdir()):
        if file.is_file():
            if file.suffix.lower() in [".pdf", ".txt"]:
                loaded_documents = load_document(str(file))
                documents.extend(loaded_documents)
    return documents

def load_uploaded_documents(uploaded_files):
    documents = []

    for file in uploaded_files:
        file_name = file.name

        extension = Path(file_name).suffix.lower()

        if extension == ".txt":
            text = file.getvalue().decode("utf-8-sig")

            document = {
                "source": file_name,
                "page": 1,
                "text": text
            }

            documents.append(document)

        elif extension == ".pdf":
            reader = PdfReader(BytesIO(file.getvalue()))

            for page_number, page in enumerate(
                reader.pages, start=1
            ):
                text = page.extract_text() or ""

                document = {
                    "source": file_name,
                    "page": page_number,
                    "text": text
                }

                documents.append(document)

        else:
            raise ValueError("Unsupported file format")

    return documents