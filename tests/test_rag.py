"""
Unit tests for the core pipeline components.

Design notes:
- These are unit tests, not integration tests: external dependencies
  (the LLM API, the vector DB, Redis) are mocked out. This keeps the
  suite fast and runnable with zero API keys / zero running services —
  important for CI, and for anyone cloning this repo to verify it works
  without first standing up infrastructure.
- Each mock boundary lines up with a module boundary we designed for
  exactly this reason (e.g. `_build_llm`, `get_vector_store_manager`
  are separate functions specifically so tests can patch them cleanly).
  This is a good example of "testability" as a reason for a design
  decision, not just an afterthought.
- A lightweight in-memory fake Redis client is used for cache/rate-limiter
  tests instead of mocking every individual redis-py call — closer to a
  real integration test of the *logic*, while still requiring no running
  Redis instance.
"""

from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document

from ingestion.chunker import chunk_documents


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------


class TestChunking:
    def test_long_document_splits_into_multiple_chunks(self):
        long_text = "This is a sentence about refund policy. " * 100
        doc = Document(
            page_content=long_text,
            metadata={"doc_id": "doc-1", "source_filename": "policy.txt"},
        )

        chunks = chunk_documents([doc], chunk_size=200, chunk_overlap=20)

        assert len(chunks) > 1

    def test_chunk_index_is_sequential_per_document(self):
        text = "word " * 500
        doc = Document(
            page_content=text,
            metadata={"doc_id": "doc-1", "source_filename": "x.txt"},
        )

        chunks = chunk_documents([doc], chunk_size=100, chunk_overlap=10)

        indices = [c.metadata["chunk_index"] for c in chunks]
        assert indices == list(range(len(chunks)))

    def test_source_metadata_propagates_to_every_chunk(self):
        text = "Sentence one. " * 50
        doc = Document(
            page_content=text,
            metadata={"doc_id": "abc123", "source_filename": "report.pdf"},
        )

        chunks = chunk_documents([doc], chunk_size=100, chunk_overlap=0)

        assert all(c.metadata["doc_id"] == "abc123" for c in chunks)
        assert all(c.metadata["source_filename"] == "report.pdf" for c in chunks)

    def test_chunk_indices_reset_per_document(self):
        """Two separate source documents should each start chunk_index at 0."""
        doc_a = Document(
            page_content="word " * 200, metadata={"doc_id": "a", "source_filename": "a.txt"}
        )
        doc_b = Document(
            page_content="word " * 200, metadata={"doc_id": "b", "source_filename": "b.txt"}
        )

        chunks = chunk_documents([doc_a, doc_b], chunk_size=100, chunk_overlap=10)

        a_indices = [c.metadata["chunk_index"] for c in chunks if c.metadata["doc_id"] == "a"]
        b_indices = [c.metadata["chunk_index"] for c in chunks if c.metadata["doc_id"] == "b"]
        assert a_indices[0] == 0
        assert b_indices[0] == 0


# ---------------------------------------------------------------------------
# RAG chain (retrieval + generation + citation assembly)
# ---------------------------------------------------------------------------


class TestRAGChain:
    @patch("rag.chain.get_vector_store_manager")
    @patch("rag.chain._build_llm")
    def test_answer_includes_citations_from_retrieved_chunks(self, mock_build_llm, mock_get_vs):
        mock_store = MagicMock()
        mock_store.similarity_search.return_value = [
            Document(
                page_content="The refund window is 30 days from purchase.",
                metadata={"doc_id": "d1", "source_filename": "policy.pdf", "chunk_index": 0},
            )
        ]
        mock_get_vs.return_value = mock_store
        mock_build_llm.return_value = MagicMock()

        from rag.chain import RAGChain

        chain = RAGChain()
        # Swap the LCEL generation chain for a stub — we're testing
        # RAGChain's orchestration logic, not the LLM's actual output.
        chain._generation_chain = MagicMock()
        chain._generation_chain.invoke.return_value = "The refund window is 30 days."

        response = chain.answer("What is the refund window?")

        assert response.answer == "The refund window is 30 days."
        assert len(response.citations) == 1
        assert response.citations[0].source_filename == "policy.pdf"
        assert response.citations[0].doc_id == "d1"

    @patch("rag.chain.get_vector_store_manager")
    @patch("rag.chain._build_llm")
    def test_empty_retrieval_short_circuits_without_calling_llm(
        self, mock_build_llm, mock_get_vs
    ):
        """
        If nothing relevant is retrieved, we should return the
        'not enough information' fallback WITHOUT spending an LLM call —
        both a cost optimization and a hallucination guard (no context
        means nothing grounds the model's answer).
        """
        mock_store = MagicMock()
        mock_store.similarity_search.return_value = []
        mock_get_vs.return_value = mock_store
        mock_build_llm.return_value = MagicMock()

        from rag.chain import RAGChain

        chain = RAGChain()
        chain._generation_chain = MagicMock()

        response = chain.answer("What is the meaning of life?")

        assert "don't have enough information" in response.answer.lower()
        assert response.citations == []
        chain._generation_chain.invoke.assert_not_called()

    @patch("rag.chain.get_vector_store_manager")
    @patch("rag.chain._build_llm")
    def test_citation_excerpt_is_truncated_for_long_chunks(self, mock_build_llm, mock_get_vs):
        long_content = "x" * 500
        mock_store = MagicMock()
        mock_store.similarity_search.return_value = [
            Document(
                page_content=long_content,
                metadata={"doc_id": "d1", "source_filename": "f.txt", "chunk_index": 0},
            )
        ]
        mock_get_vs.return_value = mock_store
        mock_build_llm.return_value = MagicMock()

        from rag.chain import RAGChain

        chain = RAGChain()
        chain._generation_chain = MagicMock()
        chain._generation_chain.invoke.return_value = "some answer"

        response = chain.answer("irrelevant question")

        assert len(response.citations[0].excerpt) <= 203  # 200 chars + "..."
        assert response.citations[0].excerpt.endswith("...")


# ---------------------------------------------------------------------------
# Caching (cache-aside logic, using a fake in-memory Redis)
# ---------------------------------------------------------------------------


class FakeRedis:
    """Minimal in-memory stand-in for the subset of redis-py used by this app."""

    def __init__(self):
        self._store: dict[str, str] = {}

    def get(self, key):
        return self._store.get(key)

    def set(self, key, value, ex=None):
        self._store[key] = value

    def hgetall(self, key):
        return self._store.get(key, {})

    def hset(self, key, mapping):
        self._store[key] = {k: str(v) for k, v in mapping.items()}

    def expire(self, key, seconds):
        pass  # no-op for tests; TTL behavior isn't under test here


class TestCaching:
    @patch("caching.redis.from_url")
    def test_cache_miss_returns_none(self, mock_from_url):
        mock_from_url.return_value = FakeRedis()
        from caching import CacheManager

        cache = CacheManager()
        assert cache.get("unseen question", top_k=4) is None

    @patch("caching.redis.from_url")
    def test_cache_set_then_get_round_trips(self, mock_from_url):
        mock_from_url.return_value = FakeRedis()
        from caching import CacheManager
        from rag.chain import Citation, RAGResponse

        cache = CacheManager()
        response = RAGResponse(
            answer="42",
            citations=[Citation("f.txt", "d1", 0, "excerpt")],
        )

        cache.set("what is the answer", top_k=4, response=response)
        result = cache.get("what is the answer", top_k=4)

        assert result is not None
        assert result.answer == "42"
        assert result.citations[0].source_filename == "f.txt"

    @patch("caching.redis.from_url")
    def test_question_normalization_treats_case_and_whitespace_as_equivalent(
        self, mock_from_url
    ):
        mock_from_url.return_value = FakeRedis()
        from caching import CacheManager
        from rag.chain import Citation, RAGResponse

        cache = CacheManager()
        response = RAGResponse(answer="answer", citations=[])
        cache.set("What Is   The Refund Policy?", top_k=4, response=response)

        # Different casing/whitespace, same underlying question -> same cache entry.
        result = cache.get("what is the refund policy?", top_k=4)
        assert result is not None
        assert result.answer == "answer"

    @patch("caching.redis.from_url")
    def test_different_top_k_produces_different_cache_entries(self, mock_from_url):
        mock_from_url.return_value = FakeRedis()
        from caching import CacheManager
        from rag.chain import RAGResponse

        cache = CacheManager()
        cache.set("question", top_k=4, response=RAGResponse(answer="k4", citations=[]))

        assert cache.get("question", top_k=4).answer == "k4"
        assert cache.get("question", top_k=10) is None


# ---------------------------------------------------------------------------
# Rate limiting (token bucket logic, using the same fake Redis)
# ---------------------------------------------------------------------------


class TestRateLimiter:
    @patch("rate_limiter.redis.from_url")
    def test_requests_within_burst_are_allowed(self, mock_from_url):
        mock_from_url.return_value = FakeRedis()
        from rate_limiter import TokenBucketRateLimiter

        limiter = TokenBucketRateLimiter()
        # Burst defaults to settings.rate_limit_burst (5) — first N requests
        # should all succeed immediately since the bucket starts full.
        results = [limiter.allow_request("user-1") for _ in range(5)]

        assert all(results)

    @patch("rate_limiter.redis.from_url")
    def test_requests_beyond_burst_are_denied(self, mock_from_url):
        mock_from_url.return_value = FakeRedis()
        from rate_limiter import TokenBucketRateLimiter

        limiter = TokenBucketRateLimiter()
        for _ in range(5):
            limiter.allow_request("user-2")

        # Bucket should now be (near) empty — the next immediate request
        # should be denied since refill takes real elapsed time.
        assert limiter.allow_request("user-2") is False

    @patch("rate_limiter.redis.from_url")
    def test_different_users_have_independent_buckets(self, mock_from_url):
        mock_from_url.return_value = FakeRedis()
        from rate_limiter import TokenBucketRateLimiter

        limiter = TokenBucketRateLimiter()
        for _ in range(5):
            limiter.allow_request("user-a")

        # user-a's bucket is exhausted, but user-b is untouched and fresh.
        assert limiter.allow_request("user-b") is True

    @patch("rate_limiter.redis.from_url")
    def test_fails_open_when_redis_unreachable(self, mock_from_url):
        import redis as redis_module

        broken_client = MagicMock()
        broken_client.hgetall.side_effect = redis_module.RedisError("connection refused")
        mock_from_url.return_value = broken_client

        from rate_limiter import TokenBucketRateLimiter

        limiter = TokenBucketRateLimiter()
        # Availability of the core API takes priority over rate-limit
        # enforcement when the limiter's own backing store is down.
        assert limiter.allow_request("user-1") is True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])