"""Repository port interfaces (Hexagonal Architecture ports)."""

from typing import Any, Protocol
from uuid import UUID

from newsroom.domain.entities import EventClusterEntity, NewsSourceEntity, RawArticleEntity
from newsroom.domain.interfaces.scrapers import ScrapedArticleData


class NewsSourceRepositoryPort(Protocol):
    """Port interface for managing news sources."""

    async def list_active(self) -> list[NewsSourceEntity]:
        """Return all active news sources."""
        ...

    async def save(self, source: NewsSourceEntity) -> NewsSourceEntity:
        """Persist a news source entity."""
        ...


class EventClusterRepositoryPort(Protocol):
    """Port interface for event cluster persistence and vector similarity lookup."""

    async def get_by_id(self, cluster_id: UUID) -> EventClusterEntity | None:
        """Retrieve an event cluster by its identifier."""
        ...

    async def save(self, cluster: EventClusterEntity) -> EventClusterEntity:
        """Persist an event cluster."""
        ...

    async def save_raw_article(self, article: RawArticleEntity) -> RawArticleEntity:
        """Persist a raw article with its vector embedding."""
        ...


class RawArticleIngestionRepositoryPort(Protocol):
    """Port interface for idempotent bulk ingestion of sources and raw articles."""

    async def sync_sources(self, source_configs: list[dict[str, Any]]) -> dict[str, UUID]:
        """Ensure all configured sources exist in storage and return `{name: id}`."""
        ...

    async def insert_new_articles(
        self,
        source_ids: dict[str, UUID],
        articles: list[ScrapedArticleData],
    ) -> int:
        """Insert only unseen articles (idempotent by external_id) and return inserted count."""
        ...
