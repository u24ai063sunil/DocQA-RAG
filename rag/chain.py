"""
The core RAG chain: retrieve relevant chunks, then generate a grounded
answer with citations back to source documents.

Design notes:
- Built with LCEL (LangChain Expression Language, the `|` pipe syntax)
  rather than the older Chain classes (e.g. RetrievalQA). LCEL chains are
  composable, support streaming natively, and make the data flow explicit
  and inspectable — all things worth being able to explain in an interview.
- The prompt explicitly instructs the model to answer ONLY from the
  provided context and to say so if the context is insufficient. This is
  the single most important guardrail against hallucination in a RAG
  system — without it, the LLM will happily answer from its own training
  data and defeat the purpose of retrieval.
- Citations are assembled from chunk metadata (source_filename, chunk_index)
  that we stamped during ingestion, not parsed out of the LLM's free-text
  answer. Parsing citations out of generated text is unreliable; attaching
  them structurally from retrieval results is not.
"""

from dataclasses import dataclass
from functools import lru_cache

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnableParallel

from config import get_settings
from vectorstore import get_vector_store_manager

_SYSTEM_PROMPT = """You are a helpful assistant answering questions using ONLY \
the provided document context.

Rules:
- If the answer is not contained in the context, say "I don't have enough \
information in the provided documents to answer that" — do not use outside \
knowledge.
- Be concise and directly answer the question.
- Do not fabricate details, numbers, or sources that are not in the context.

Context:
{context}
"""

_USER_PROMPT = "Question: {question}"


@dataclass
class Citation:
    """A single source reference backing an answer."""

    source_filename: str
    doc_id: str
    chunk_index: int
    excerpt: str


@dataclass
class RAGResponse:
    """The full result of a RAG query: the answer plus its supporting citations."""

    answer: str
    citations: list[Citation]


def _format_context(documents: list[Document]) -> str:
    """
    Turn retrieved chunks into a single context string for the prompt.

    Each chunk is labeled with an index so the model *could* reference
    "[1]", "[2]" etc. in its answer if prompted to, though citation
    assembly here doesn't depend on that — it's derived independently
    from the retrieved Documents themselves (see _build_citations).
    """
    parts = []
    for i, doc in enumerate(documents, start=1):
        source = doc.metadata.get("source_filename", "unknown")
        parts.append(f"[{i}] (source: {source})\n{doc.page_content}")
    return "\n\n".join(parts)


def _build_citations(documents: list[Document]) -> list[Citation]:
    """Convert retrieved Documents into structured Citation objects for the API response."""
    citations = []
    for doc in documents:
        excerpt = doc.page_content[:200].strip()
        if len(doc.page_content) > 200:
            excerpt += "..."
        citations.append(
            Citation(
                source_filename=doc.metadata.get("source_filename", "unknown"),
                doc_id=doc.metadata.get("doc_id", "unknown"),
                chunk_index=doc.metadata.get("chunk_index", -1),
                excerpt=excerpt,
            )
        )
    return citations


def _build_llm():
    """Select the chat model based on settings.llm_provider (mirrors vectorstore's pattern)."""
    settings = get_settings()

    if settings.llm_provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=settings.llm_model_name,
            api_key=settings.openai_api_key,
            temperature=0,  # deterministic, factual answers over creative ones
        )

    if settings.llm_provider == "ollama":
        from langchain_community.chat_models import ChatOllama

        return ChatOllama(
            model=settings.ollama_model_name,
            base_url=settings.ollama_base_url,
            temperature=0,
        )

    raise ValueError(f"Unknown llm_provider: {settings.llm_provider}")


class RAGChain:
    """
    Wraps retrieval + generation into a single callable.

    Kept as a class (rather than a bare LCEL chain at module scope) so it
    can hold the vector store manager and LLM as instance state, and so
    `answer()` can return a structured RAGResponse (answer + citations)
    instead of a raw string — LCEL alone would give us just the text.
    """

    def __init__(self) -> None:
        self._vector_store = get_vector_store_manager()
        self._llm = _build_llm()
        self._prompt = ChatPromptTemplate.from_messages(
            [("system", _SYSTEM_PROMPT), ("human", _USER_PROMPT)]
        )
        # LCEL chain: prompt -> LLM -> parse to plain string.
        # Retrieval happens outside this chain (in answer()) because we
        # need the raw Document objects afterward to build citations —
        # folding retrieval into the chain would lose that structure.
        self._generation_chain = self._prompt | self._llm | StrOutputParser()

    def answer(self, question: str, k: int | None = None) -> RAGResponse:
        """
        Run the full retrieve-then-generate pipeline for a single question.

        Args:
            question: the user's natural-language question.
            k: number of chunks to retrieve; defaults to settings.retrieval_top_k.

        Returns:
            RAGResponse containing the generated answer and the citations
            that backed it.
        """
        retrieved_docs = self._vector_store.similarity_search(question, k=k)

        if not retrieved_docs:
            return RAGResponse(
                answer=(
                    "I don't have enough information in the provided "
                    "documents to answer that."
                ),
                citations=[],
            )

        context = _format_context(retrieved_docs)
        answer_text = self._generation_chain.invoke(
            {"context": context, "question": question}
        )
        citations = _build_citations(retrieved_docs)

        return RAGResponse(answer=answer_text, citations=citations)


@lru_cache
def get_rag_chain() -> RAGChain:
    """Cached singleton accessor — building the chain (esp. the LLM client) isn't free."""
    return RAGChain()