"""Hexagonal port interfaces for embeddings and pgvector similarity clustering."""

from dataclasses import dataclass
from typing import Protocol
from uuid import UUID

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
