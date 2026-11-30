"""PostgreSQL + pgvector HNSW cosine similarity repository for event clustering."""

from datetime import UTC, datetime, timedelta
from uuid import UUID

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from newsroom.domain.entities import EventClusterEntity, RawArticleEntity
from newsroom.domain.enums import ClusterStatus, EventCategory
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

    async def create_standalone_cluster(
        self,
        cluster: EventClusterEntity,
    ) -> EventClusterEntity:
        """Persist a standalone event cluster for deterministic daily cards (pharmacy/outages)."""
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
        await self.session.commit()
        return cluster

    async def list_pending_clusters(
        self,
        *,
        lookback_hours: int = 24,
        limit: int = 15,
    ) -> list[tuple[EventClusterEntity, list[RawArticleEntity]]]:
        """Return recent NEW event clusters along with their linked raw articles."""
        cutoff = datetime.now(UTC) - timedelta(hours=lookback_hours)
        cluster_stmt = (
            select(EventClusterModel)
            .where(
                EventClusterModel.status == ClusterStatus.NEW.value,
                EventClusterModel.first_seen_at >= cutoff,
            )
            .order_by(EventClusterModel.updated_at.desc())
            .limit(limit)
        )
        cluster_rows = (await self.session.execute(cluster_stmt)).scalars().all()
        if not cluster_rows:
            return []

        cluster_ids = [row.id for row in cluster_rows]
        art_stmt = (
            select(RawArticleModel)
            .where(RawArticleModel.cluster_id.in_(cluster_ids))
            .order_by(RawArticleModel.published_at.desc())
        )
        article_rows = (await self.session.execute(art_stmt)).scalars().all()

        articles_by_cluster: dict[UUID, list[RawArticleEntity]] = {cid: [] for cid in cluster_ids}
        for art in article_rows:
            if art.cluster_id is None:
                continue
            articles_by_cluster[art.cluster_id].append(
                RawArticleEntity(
                    id=art.id,
                    source_id=art.source_id,
                    cluster_id=art.cluster_id,
                    external_id=art.external_id,
                    title=art.title,
                    content=art.content,
                    media_urls=list(art.media_urls or []),
                    embedding=None,
                    published_at=art.published_at,
                    scraped_at=art.scraped_at,
                )
            )

        results: list[tuple[EventClusterEntity, list[RawArticleEntity]]] = []
        for row in cluster_rows:
            try:
                cat = EventCategory(row.category)
            except ValueError:
                cat = EventCategory.BELEDIYE
            try:
                st = ClusterStatus(row.status)
            except ValueError:
                st = ClusterStatus.NEW

            entity = EventClusterEntity(
                id=row.id,
                canonical_title=row.canonical_title,
                category=cat,
                district=row.district,
                neighborhood=row.neighborhood,
                latitude=row.latitude,
                longitude=row.longitude,
                urgency_score=row.urgency_score,
                status=st,
                first_seen_at=row.first_seen_at,
                updated_at=row.updated_at,
            )
            results.append((entity, articles_by_cluster.get(row.id, [])))
        return results

    async def update_cluster_editorial_state(
        self,
        cluster_id: UUID,
        *,
        status: ClusterStatus,
        urgency_score: int | None = None,
        category: EventCategory | None = None,
        neighborhood: str | None = None,
    ) -> None:
        """Update cluster status and refined AI metadata after editorial processing."""
        values: dict[str, object] = {
            "status": status.value,
            "updated_at": datetime.now(UTC),
        }
        if urgency_score is not None:
            values["urgency_score"] = urgency_score
        if category is not None:
            values["category"] = category.value
        if neighborhood is not None:
            values["neighborhood"] = neighborhood

        await self.session.execute(
            update(EventClusterModel).where(EventClusterModel.id == cluster_id).values(**values)
        )
        await self.session.commit()
