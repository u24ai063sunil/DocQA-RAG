"""
Vector store wrapper around ChromaDB.

Design notes:
- We wrap Chroma behind a `VectorStoreManager` class rather than calling
  the LangChain Chroma object directly everywhere else in the app. This
  gives us one place to swap the underlying store (e.g. to FAISS or
  Pinecone) later without touching ingestion or RAG chain code —
  dependency inversion applied to a vector DB.
- Embedding provider (OpenAI vs local sentence-transformers) is selected
  once here based on settings, so the rest of the app never has to think
  about which embedding backend is in use.
- `get_vector_store_manager()` is cached the same way `get_settings()` is:
  building a Chroma client/collection is not free, and every part of the
  app should share one instance rather than re-opening the DB per call.
"""

from functools import lru_cache

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from config import get_settings


def _build_embeddings() -> Embeddings:
    """
    Select the embedding backend based on settings.llm_provider.

    Kept as a free function (not a method) because it has no state of its
    own — it's a pure factory, easy to unit test in isolation.
    """
    settings = get_settings()

    if settings.llm_provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(
            model=settings.embedding_model_name,
            api_key=settings.openai_api_key,
        )

    if settings.llm_provider == "ollama":
        # Local, no-cost fallback — good for development without API keys.
        from langchain_community.embeddings import HuggingFaceEmbeddings

        return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    raise ValueError(f"Unknown llm_provider: {settings.llm_provider}")


class VectorStoreManager:
    """Thin wrapper around a Chroma collection for add/search/delete operations."""

    def __init__(self) -> None:
        settings = get_settings()
        self._embeddings = _build_embeddings()
        self._store = Chroma(
            collection_name=settings.collection_name,
            embedding_function=self._embeddings,
            persist_directory=settings.vector_store_dir,
        )

    def add_documents(self, documents: list[Document]) -> list[str]:
        """
        Embed and persist a batch of chunked documents.

        Returns the list of Chroma-assigned IDs, which callers can store
        alongside doc_id in a metadata DB if they need fine-grained
        deletion/audit later.
        """
        if not documents:
            return []
        return self._store.add_documents(documents)

    def similarity_search(
        self, query: str, k: int | None = None
    ) -> list[Document]:
        """
        Retrieve the top-k most relevant chunks for a query.

        This is a thin pass-through today, but centralizing it here means
        we can later add hybrid search (BM25 + vector), metadata filtering,
        or re-ranking without changing call sites in rag/chain.py.
        """
        settings = get_settings()
        k = k or settings.retrieval_top_k
        return self._store.similarity_search(query, k=k)

    def delete_by_doc_id(self, doc_id: str) -> None:
        """
        Remove all chunks belonging to a given source document.

        Needed for a real ingestion lifecycle: if a document is re-uploaded
        or deleted, stale chunks shouldn't keep showing up in retrieval.
        """
        self._store.delete(where={"doc_id": doc_id})

    @property
    def raw_store(self) -> Chroma:
        """Escape hatch for advanced use (e.g. building a retriever object)."""
        return self._store


@lru_cache
def get_vector_store_manager() -> VectorStoreManager:
    """Cached singleton accessor — see module docstring for rationale."""
    return VectorStoreManager()