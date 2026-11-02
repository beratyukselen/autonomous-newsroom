"""Repository port interfaces (Hexagonal Architecture ports)."""

from typing import Protocol
from uuid import UUID

from newsroom.domain.entities import EventClusterEntity, NewsSourceEntity, RawArticleEntity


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
