"""
Document loading.

Design notes:
- Each file type gets its own LangChain loader; we dispatch on extension
  rather than trying to sniff content, since the upload endpoint already
  validates extensions against settings.allowed_extensions.
- Loaders return LangChain `Document` objects, each with `page_content`
  and a `metadata` dict. We enrich metadata here (source filename, doc_id)
  so citations later in the RAG chain can point back to the right file.
- Raising a custom exception (UnsupportedFileTypeError) instead of a bare
  ValueError makes it easy for the API layer to catch it and return a
  clean 400 rather than a generic 500.
"""

from pathlib import Path

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    UnstructuredMarkdownLoader,
    UnstructuredWordDocumentLoader,
)
from langchain_core.documents import Document


class UnsupportedFileTypeError(Exception):
    """Raised when a file's extension isn't in the supported loader map."""


_LOADER_MAP = {
    ".pdf": PyPDFLoader,
    ".txt": TextLoader,
    ".md": UnstructuredMarkdownLoader,
    ".docx": UnstructuredWordDocumentLoader,
}


def load_document(file_path: str, doc_id: str) -> list[Document]:
    """
    Load a single file from disk into a list of LangChain Documents.

    Args:
        file_path: path to the file on disk (already saved by the upload
            endpoint before this function is called).
        doc_id: a stable identifier for this document (e.g. a UUID assigned
            at upload time), stamped into metadata so later retrieval
            results can be traced back to the source document.

    Returns:
        A list of Document objects. PDF loaders typically return one
        Document per page; text/markdown loaders return a single Document
        for the whole file. Either way, chunking happens in a separate step.

    Raises:
        UnsupportedFileTypeError: if the file extension has no registered loader.
        FileNotFoundError: if file_path does not exist.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"No such file: {file_path}")

    extension = path.suffix.lower()
    loader_cls = _LOADER_MAP.get(extension)
    if loader_cls is None:
        raise UnsupportedFileTypeError(
            f"Unsupported file type '{extension}'. "
            f"Supported types: {list(_LOADER_MAP.keys())}"
        )

    loader = loader_cls(str(path))
    documents = loader.load()

    # Stamp consistent metadata across every chunk/page for this document,
    # so downstream retrieval + citation logic doesn't need to re-derive it.
    for doc in documents:
        doc.metadata["doc_id"] = doc_id
        doc.metadata["source_filename"] = path.name

    return documents