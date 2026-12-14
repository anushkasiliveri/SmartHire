"""Read text from PDF, DOCX and TXT resumes."""
import io


def read_resume(file_obj, filename: str) -> str:
    """file_obj: bytes or a file-like object (e.g. a Streamlit UploadedFile)."""
    name = filename.lower()
    data = file_obj if isinstance(file_obj, (bytes, bytearray)) else file_obj.read()
    if name.endswith(".pdf"):
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(data))
        return "\n".join((p.extract_text() or "") for p in reader.pages)
    if name.endswith(".docx"):
        import docx
        d = docx.Document(io.BytesIO(data))
        return "\n".join(p.text for p in d.paragraphs)
    return data.decode("utf-8", errors="ignore")
