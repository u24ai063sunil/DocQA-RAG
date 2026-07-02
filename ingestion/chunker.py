"""
Document chunking.

Why chunk at all:
- Embedding models have limited context windows, and retrieval quality
  degrades if chunks are too large (dilutes the embedding's semantic
  focus) or too small (loses surrounding context needed to answer a
  question). Chunk size/overlap are tuned, not arbitrary.
- Overlap between consecutive chunks prevents an answer-relevant sentence
  from being split exactly at a chunk boundary and losing context on
  both sides.

We use RecursiveCharacterTextSplitter because it tries paragraph -> sentence
-> word boundaries in order, rather than a naive fixed-character cut, which
keeps chunks semantically coherent.
"""

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import get_settings


def chunk_documents(
    documents: list[Document],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[Document]:
    """
    Split loaded documents into smaller chunks suitable for embedding.

    Args:
        documents: raw Document objects from ingestion.loader.load_document.
        chunk_size: max characters per chunk. Defaults to settings.chunk_size.
        chunk_overlap: characters shared between consecutive chunks.
            Defaults to settings.chunk_overlap.

    Returns:
        A flat list of chunked Document objects. Each retains the parent
        document's metadata (doc_id, source_filename) and gains a
        `chunk_index` so citations can reference "doc X, chunk N".
    """
    settings = get_settings()
    # NOTE: use "is None" rather than "or" — chunk_overlap=0 is a valid,
    # meaningful value (no overlap) and must not be silently replaced by
    # the default just because 0 is falsy in Python.
    chunk_size = chunk_size if chunk_size is not None else settings.chunk_size
    chunk_overlap = chunk_overlap if chunk_overlap is not None else settings.chunk_overlap

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = splitter.split_documents(documents)

    # Tag each chunk with its position within the source document. This is
    # cheap to compute now and saves the RAG layer from having to guess
    # ordering later when assembling citations.
    doc_chunk_counters: dict[str, int] = {}
    for chunk in chunks:
        doc_id = chunk.metadata.get("doc_id", "unknown")
        idx = doc_chunk_counters.get(doc_id, 0)
        chunk.metadata["chunk_index"] = idx
        doc_chunk_counters[doc_id] = idx + 1

    return chunks