"""SQLAlchemy and in-memory repositories for generated posts and daily publish quota stats."""

from collections import Counter
from datetime import UTC, datetime
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from newsroom.domain.entities import GeneratedPostEntity
from newsroom.domain.enums import ApprovalStatus, EventCategory, TemplateType
from newsroom.domain.interfaces.publishers import DailyPublishStats
from newsroom.infrastructure.db.models import EventClusterModel, GeneratedPostModel


def _model_to_entity(model: GeneratedPostModel) -> GeneratedPostEntity:
    return GeneratedPostEntity(
        id=model.id,
        cluster_id=model.cluster_id,
        template_type=TemplateType(model.template_type),
        template_payload=dict(model.template_payload or {}),
        rendered_image_path=model.rendered_image_path,
        caption=model.caption,
        approval_status=ApprovalStatus(model.approval_status),
        instagram_media_id=model.instagram_media_id,
        published_at=model.published_at,
    )


class SqlAlchemyPostRepository:
    """Async PostgreSQL implementation of `PostRepositoryPort`."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create_post(
        self,
        post: GeneratedPostEntity,
        *,
        category: EventCategory,
    ) -> GeneratedPostEntity:
        """Persist a newly rendered post draft into `generated_posts`."""
        payload = dict(post.template_payload)
        payload.setdefault("category", category.value)
        model = GeneratedPostModel(
            id=post.id,
            cluster_id=post.cluster_id,
            template_type=post.template_type.value,
            template_payload=payload,
            rendered_image_path=post.rendered_image_path,
            caption=post.caption,
            approval_status=post.approval_status.value,
            instagram_media_id=post.instagram_media_id,
            published_at=post.published_at,
        )
        self.session.add(model)
        await self.session.commit()
        await self.session.refresh(model)
        return _model_to_entity(model)

    async def get_post(self, post_id: UUID) -> GeneratedPostEntity | None:
        """Fetch a generated post by UUID."""
        model = await self.session.get(GeneratedPostModel, post_id)
        if model is None:
            return None
        return _model_to_entity(model)

    async def get_post_category(self, post_id: UUID) -> EventCategory:
        """Resolve event category from payload metadata or linked `event_clusters` row."""
        model = await self.session.get(GeneratedPostModel, post_id)
        if model is None:
            return EventCategory.BELEDIYE

        raw_cat = (model.template_payload or {}).get("category")
        if isinstance(raw_cat, str):
            try:
                return EventCategory(raw_cat)
            except ValueError:
                pass

        cluster = await self.session.get(EventClusterModel, model.cluster_id)
        if cluster is not None:
            try:
                return EventCategory(cluster.category)
            except ValueError:
                pass
        return EventCategory.BELEDIYE

    async def update_approval_status(
        self,
        post_id: UUID,
        status: ApprovalStatus,
    ) -> GeneratedPostEntity | None:
        """Update HITL approval status for a post."""
        model = await self.session.get(GeneratedPostModel, post_id)
        if model is None:
            return None
        model.approval_status = status.value
        await self.session.commit()
        await self.session.refresh(model)
        return _model_to_entity(model)

    async def update_caption(
        self,
        post_id: UUID,
        new_caption: str,
    ) -> GeneratedPostEntity | None:
        """Update post caption following an editor text edit."""
        model = await self.session.get(GeneratedPostModel, post_id)
        if model is None:
            return None
        model.caption = new_caption.strip()
        await self.session.commit()
        await self.session.refresh(model)
        return _model_to_entity(model)

    async def update_rendered_media(
        self,
        post_id: UUID,
        *,
        rendered_image_path: str,
        template_type: TemplateType,
        template_payload: dict[str, object],
        caption: str | None = None,
    ) -> GeneratedPostEntity | None:
        """Persist freshly regenerated visual asset paths and template metadata."""
        model = await self.session.get(GeneratedPostModel, post_id)
        if model is None:
            return None
        model.rendered_image_path = rendered_image_path
        model.template_type = template_type.value
        model.template_payload = dict(template_payload)
        if caption is not None:
            model.caption = caption.strip()
        await self.session.commit()
        await self.session.refresh(model)
        return _model_to_entity(model)

    async def mark_published(
        self,
        post_id: UUID,
        *,
        instagram_media_id: str,
        published_at: datetime | None = None,
    ) -> GeneratedPostEntity | None:
        """Record Instagram media ID and publication timestamp."""
        model = await self.session.get(GeneratedPostModel, post_id)
        if model is None:
            return None
        model.instagram_media_id = instagram_media_id
        model.published_at = published_at or datetime.now(UTC)
        if model.approval_status != ApprovalStatus.AUTO_APPROVED.value:
            model.approval_status = ApprovalStatus.APPROVED.value
        await self.session.commit()
        await self.session.refresh(model)
        return _model_to_entity(model)

    async def list_scheduled_posts(self, limit: int = 10) -> list[GeneratedPostEntity]:
        """Return queued SCHEDULED posts prioritized by cluster urgency."""
        stmt = (
            select(GeneratedPostModel)
            .outerjoin(EventClusterModel, GeneratedPostModel.cluster_id == EventClusterModel.id)
            .where(GeneratedPostModel.approval_status == ApprovalStatus.SCHEDULED.value)
            .where(GeneratedPostModel.instagram_media_id.is_(None))
            .order_by(EventClusterModel.urgency_score.desc().nullslast())
            .limit(limit)
        )
        rows = (await self.session.execute(stmt)).scalars().all()
        return [_model_to_entity(row) for row in rows]

    async def get_today_publish_stats(
        self,
        *,
        since_utc: datetime,
    ) -> DailyPublishStats:
        """Aggregate today's published AI count, pharmacy count, categories, and cooldown anchor."""
        stmt = (
            select(GeneratedPostModel, EventClusterModel.category)
            .outerjoin(EventClusterModel, GeneratedPostModel.cluster_id == EventClusterModel.id)
            .where(GeneratedPostModel.published_at.is_not(None))
            .where(GeneratedPostModel.published_at >= since_utc)
            .where(GeneratedPostModel.instagram_media_id.is_not(None))
            .order_by(GeneratedPostModel.published_at.desc())
        )
        rows = (await self.session.execute(stmt)).all()

        ai_count = 0
        pharmacy_count = 0
        categories: Counter[EventCategory] = Counter()
        last_published_at: datetime | None = None

        for post_model, cluster_cat in rows:
            raw_cat = (post_model.template_payload or {}).get("category") or cluster_cat
            try:
                cat = EventCategory(str(raw_cat))
            except ValueError:
                cat = EventCategory.BELEDIYE

            if (
                post_model.template_type == TemplateType.PHARMACY_DUTY.value
                or cat == EventCategory.ECZANE
            ):
                pharmacy_count += 1
            elif post_model.template_type == TemplateType.POWER_OUTAGE.value:
                continue
            else:
                if last_published_at is None and post_model.published_at is not None:
                    last_published_at = post_model.published_at
                ai_count += 1
                categories[cat] += 1

        return DailyPublishStats(
            published_ai_today=ai_count,
            published_pharmacy_today=pharmacy_count,
            category_counts_today=dict(categories),
            last_published_at=last_published_at,
        )


class InMemoryPostRepository:
    """Fast in-memory `PostRepositoryPort` for unit tests and local dry-run workflows."""

    def __init__(self) -> None:
        self._posts: dict[UUID, GeneratedPostEntity] = {}
        self._categories: dict[UUID, EventCategory] = {}

    async def create_post(
        self,
        post: GeneratedPostEntity,
        *,
        category: EventCategory,
    ) -> GeneratedPostEntity:
        post.template_payload.setdefault("category", category.value)
        self._posts[post.id] = post
        self._categories[post.id] = category
        return post

    async def get_post(self, post_id: UUID) -> GeneratedPostEntity | None:
        return self._posts.get(post_id)

    async def get_post_category(self, post_id: UUID) -> EventCategory:
        return self._categories.get(post_id, EventCategory.BELEDIYE)

    async def update_approval_status(
        self,
        post_id: UUID,
        status: ApprovalStatus,
    ) -> GeneratedPostEntity | None:
        post = self._posts.get(post_id)
        if post is None:
            return None
        post.approval_status = status
        return post

    async def update_caption(
        self,
        post_id: UUID,
        new_caption: str,
    ) -> GeneratedPostEntity | None:
        post = self._posts.get(post_id)
        if post is None:
            return None
        post.caption = new_caption.strip()
        return post

    async def update_rendered_media(
        self,
        post_id: UUID,
        *,
        rendered_image_path: str,
        template_type: TemplateType,
        template_payload: dict[str, object],
        caption: str | None = None,
    ) -> GeneratedPostEntity | None:
        post = self._posts.get(post_id)
        if post is None:
            return None
        post.rendered_image_path = rendered_image_path
        post.template_type = template_type
        post.template_payload = dict(template_payload)
        if caption is not None:
            post.caption = caption.strip()
        return post

    async def mark_published(
        self,
        post_id: UUID,
        *,
        instagram_media_id: str,
        published_at: datetime | None = None,
    ) -> GeneratedPostEntity | None:
        post = self._posts.get(post_id)
        if post is None:
            return None
        post.instagram_media_id = instagram_media_id
        post.published_at = published_at or datetime.now(UTC)
        if post.approval_status != ApprovalStatus.AUTO_APPROVED:
            post.approval_status = ApprovalStatus.APPROVED
        return post

    async def list_scheduled_posts(self, limit: int = 10) -> list[GeneratedPostEntity]:
        scheduled = [
            post
            for post in self._posts.values()
            if post.approval_status == ApprovalStatus.SCHEDULED and post.instagram_media_id is None
        ]
        scheduled.sort(
            key=lambda p: float(p.template_payload.get("explore_score", 0.0)),
            reverse=True,
        )
        return scheduled[:limit]

    async def get_today_publish_stats(
        self,
        *,
        since_utc: datetime,
    ) -> DailyPublishStats:
        ai_count = 0
        pharmacy_count = 0
        categories: Counter[EventCategory] = Counter()
        last_published_at: datetime | None = None

        published = [
            p
            for p in self._posts.values()
            if p.published_at is not None
            and p.published_at >= since_utc
            and p.instagram_media_id is not None
        ]
        published.sort(key=lambda p: p.published_at or since_utc, reverse=True)

        for post in published:
            cat = self._categories.get(post.id, EventCategory.BELEDIYE)
            if post.template_type == TemplateType.PHARMACY_DUTY or cat == EventCategory.ECZANE:
                pharmacy_count += 1
            elif post.template_type == TemplateType.POWER_OUTAGE:
                continue
            else:
                if last_published_at is None:
                    last_published_at = post.published_at
                ai_count += 1
                categories[cat] += 1

        return DailyPublishStats(
            published_ai_today=ai_count,
            published_pharmacy_today=pharmacy_count,
            category_counts_today=dict(categories),
            last_published_at=last_published_at,
        )
