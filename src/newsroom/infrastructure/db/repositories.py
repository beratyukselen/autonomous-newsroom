"""Async SQLAlchemy 2.0 PostgreSQL repositories with atomic ON CONFLICT idempotency."""

from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from newsroom.domain.interfaces.scrapers import ScrapedArticleData
from newsroom.infrastructure.db.models import NewsSourceModel, RawArticleModel


class SqlAlchemyIngestionRepository:
    """Persists configured news sources and scraped articles idempotently in PostgreSQL."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def sync_sources(self, source_configs: list[dict[str, Any]]) -> dict[str, UUID]:
        """Upsert configured sources into `news_sources` and return `{name: uuid}` map."""
        rows_to_insert = [
            {
                "id": uuid4(),
                "name": str(cfg["name"]),
                "source_type": str(cfg.get("source_type", "RSS")),
                "base_url": str(cfg["base_url"]),
                "trust_score": int(cfg.get("trust_score", 80)),
                "is_active": bool(cfg.get("is_active", True)),
            }
            for cfg in source_configs
            if cfg.get("name") and cfg.get("base_url")
        ]

        if rows_to_insert:
            stmt = (
                pg_insert(NewsSourceModel)
                .values(rows_to_insert)
                .on_conflict_do_nothing(index_elements=["name"])
            )
            await self.session.execute(stmt)
            await self.session.commit()

        result = await self.session.execute(select(NewsSourceModel.name, NewsSourceModel.id))
        return dict(result.tuples().all())

    async def insert_new_articles(
        self,
        source_ids: dict[str, UUID],
        articles: list[ScrapedArticleData],
    ) -> int:
        """Atomically insert unseen articles using PostgreSQL `ON CONFLICT DO NOTHING`."""
        now = datetime.now(UTC)
        rows: list[dict[str, Any]] = []
        seen_batch_ids: set[str] = set()

        for article in articles:
            source_id = source_ids.get(article.source_name)
            if source_id is None or article.external_id in seen_batch_ids:
                continue
            seen_batch_ids.add(article.external_id)
            rows.append(
                {
                    "id": uuid4(),
                    "source_id": source_id,
                    "cluster_id": None,
                    "external_id": article.external_id,
                    "title": article.title[:512],
                    "content": article.content,
                    "media_urls": article.media_urls,
                    "embedding": None,
                    "published_at": article.published_at,
                    "scraped_at": now,
                }
            )

        if not rows:
            return 0

        stmt = (
            pg_insert(RawArticleModel)
            .values(rows)
            .on_conflict_do_nothing(index_elements=["external_id"])
            .returning(RawArticleModel.id)
        )
        result = await self.session.execute(stmt)
        inserted_ids = result.scalars().all()
        await self.session.commit()
        return len(inserted_ids)
