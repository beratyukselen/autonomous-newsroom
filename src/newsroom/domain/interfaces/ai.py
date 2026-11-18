"""Hexagonal port interfaces for embeddings, pgvector clustering, LLMs, and LLMOps."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol
from uuid import UUID

from pydantic import BaseModel

from newsroom.domain.entities import EventClusterEntity, RawArticleEntity


class EmbeddingProviderPort(Protocol):
    """Port interface for converting article text into dense fixed-size vectors."""

    @property
    def dimension(self) -> int:
        """Dimensionality of output vectors (e.g. 1536)."""
        ...

    async def embed_text(self, text: str) -> list[float]:
        """Generate a normalized embedding vector for a single text string."""
        ...

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Generate normalized embedding vectors for a batch of texts."""
        ...


@dataclass(frozen=True, slots=True)
class SimilarityMatch:
    """Closest historical event cluster match returned by pgvector cosine search."""

    cluster_id: UUID
    canonical_title: str
    similarity: float
    matched_article_id: UUID


class VectorClusterRepositoryPort(Protocol):
    """Port interface for pgvector semantic deduplication and event cluster persistence."""

    async def list_unclustered_articles(self, limit: int = 50) -> list[RawArticleEntity]:
        """Fetch scraped raw articles that have not yet been assigned to an event cluster."""
        ...

    async def find_most_similar_cluster(
        self,
        embedding: list[float],
        lookback_hours: int = 24,
    ) -> SimilarityMatch | None:
        """Find the nearest clustered article within `lookback_hours` via cosine distance."""
        ...

    async def attach_article_to_cluster(
        self,
        article_id: UUID,
        cluster_id: UUID,
        embedding: list[float],
    ) -> None:
        """Link a duplicate/follow-up raw article to an existing event cluster."""
        ...

    async def create_cluster_for_article(
        self,
        article_id: UUID,
        embedding: list[float],
        cluster: EventClusterEntity,
    ) -> EventClusterEntity:
        """Create a brand new event cluster and bind the initiating raw article to it."""
        ...


@dataclass(frozen=True, slots=True)
class LLMCallResult[T: BaseModel]:
    """Typed LLM response bundled with latency and token telemetry for LLMOps."""

    parsed: T
    model_name: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0


class StructuredLLMClientPort(Protocol):
    """Port for invoking an LLM with strict Pydantic JSON schema enforcement."""

    async def generate_structured[T: BaseModel](
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
    ) -> LLMCallResult[T]:
        """Call the configured LLM and validate the output into `response_model`."""
        ...


class ImageGeneratorPort(Protocol):
    """Port for generating text-free cinematic fallback news backgrounds."""

    async def generate_background(self, prompt: str, output_path: Path) -> Path:
        """Generate or synthesize a clean 1080x900 background image at `output_path`."""
        ...


class LLMOpsTracerPort(Protocol):
    """Port for recording multi-agent traces, token counts, and latencies (e.g. Langfuse)."""

    def start_trace(self, name: str, metadata: dict[str, Any] | None = None) -> str:
        """Initialize a new workflow trace and return its trace identifier."""
        ...

    async def record_generation(
        self,
        trace_id: str,
        agent_name: str,
        model_name: str,
        input_preview: str,
        output_preview: str,
        prompt_tokens: int,
        completion_tokens: int,
        latency_ms: float,
    ) -> None:
        """Log a single agent generation span under `trace_id`."""
        ...
