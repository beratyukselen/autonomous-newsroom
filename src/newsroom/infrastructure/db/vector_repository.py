"""PostgreSQL + pgvector HNSW cosine similarity repository for event clustering."""

from datetime import UTC, datetime, timedelta
from uuid import UUID

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from newsroom.domain.entities import EventClusterEntity, RawArticleEntity
from newsroom.domain.interfaces.ai import SimilarityMatch
from newsroom.infrastructure.db.models import EventClusterModel, RawArticleModel


class SqlAlchemyVectorClusterRepository:
    """Queries and mutates `raw_articles` and `event_clusters` using pgvector cosine distance."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def list_unclustered_articles(self, limit: int = 50) -> list[RawArticleEntity]:
        """Return newest raw articles awaiting deduplication and clustering."""
        stmt = (
            select(RawArticleModel)
            .where(RawArticleModel.cluster_id.is_(None))
            .order_by(RawArticleModel.scraped_at.asc())
            .limit(limit)
        )
        rows = (await self.session.execute(stmt)).scalars().all()
        return [
            RawArticleEntity(
                id=row.id,
                source_id=row.source_id,
                cluster_id=row.cluster_id,
                external_id=row.external_id,
                title=row.title,
                content=row.content,
                media_urls=list(row.media_urls or []),
                embedding=list(row.embedding) if row.embedding is not None else None,
                published_at=row.published_at,
                scraped_at=row.scraped_at,
            )
            for row in rows
        ]

    async def find_most_similar_cluster(
        self,
        embedding: list[float],
        lookback_hours: int = 24,
    ) -> SimilarityMatch | None:
        """Find nearest clustered article within `lookback_hours` via pgvector `<=>` operator."""
        cutoff = datetime.now(UTC) - timedelta(hours=lookback_hours)
        distance_expr = RawArticleModel.embedding.cosine_distance(embedding)

        stmt = (
            select(
                RawArticleModel.id,
                RawArticleModel.cluster_id,
                EventClusterModel.canonical_title,
                distance_expr.label("cosine_distance"),
            )
            .join(EventClusterModel, RawArticleModel.cluster_id == EventClusterModel.id)
            .where(
                RawArticleModel.cluster_id.is_not(None),
                RawArticleModel.embedding.is_not(None),
                RawArticleModel.scraped_at >= cutoff,
            )
            .order_by(distance_expr.asc())
            .limit(1)
        )
        row = (await self.session.execute(stmt)).first()
        if row is None or row.cluster_id is None:
            return None

        cosine_dist = float(row.cosine_distance)
        similarity = max(-1.0, min(1.0, 1.0 - cosine_dist))
        return SimilarityMatch(
            cluster_id=row.cluster_id,
            canonical_title=str(row.canonical_title),
            similarity=similarity,
            matched_article_id=row.id,
        )

    async def attach_article_to_cluster(
        self,
        article_id: UUID,
        cluster_id: UUID,
        embedding: list[float],
    ) -> None:
        """Bind a duplicate/corroborating raw article to an existing cluster and bump timestamp."""
        now = datetime.now(UTC)
        await self.session.execute(
            update(RawArticleModel)
            .where(RawArticleModel.id == article_id)
            .values(cluster_id=cluster_id, embedding=embedding)
        )
        await self.session.execute(
            update(EventClusterModel)
            .where(EventClusterModel.id == cluster_id)
            .values(updated_at=now)
        )
        await self.session.commit()

    async def create_cluster_for_article(
        self,
        article_id: UUID,
        embedding: list[float],
        cluster: EventClusterEntity,
    ) -> EventClusterEntity:
        """Insert a new `event_clusters` row and link the originating raw article atomically."""
        model = EventClusterModel(
            id=cluster.id,
            canonical_title=cluster.canonical_title[:512],
            category=cluster.category.value,
            district=cluster.district,
            neighborhood=cluster.neighborhood,
            latitude=cluster.latitude,
            longitude=cluster.longitude,
            urgency_score=cluster.urgency_score,
            status=cluster.status.value,
            first_seen_at=cluster.first_seen_at,
            updated_at=cluster.updated_at,
        )
        self.session.add(model)
        await self.session.flush()

        await self.session.execute(
            update(RawArticleModel)
            .where(RawArticleModel.id == article_id)
            .values(cluster_id=cluster.id, embedding=embedding)
        )
        await self.session.commit()
        return cluster
