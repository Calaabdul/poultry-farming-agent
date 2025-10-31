import io

def extract_text_with_docling(file_name: str, data: bytes) -> str:
    """Use Docling to extract text for PDFs; decode text/markdown directly."""
    if file_name.lower().endswith(".pdf"):
        from docling.document_converter import DocumentConverter  # type: ignore

        conv = DocumentConverter()
        result = conv.convert(io.BytesIO(data))  # type: ignore
        if hasattr(result, "text") and result.text:
            return result.text
        if hasattr(result, "to_text"):
            return result.to_text()  # type: ignore
        return ""
    return data.decode("utf-8", errors="ignore")
