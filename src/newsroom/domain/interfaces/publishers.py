"""Domain port interfaces for Human-in-the-Loop review, post storage, and Instagram publishing."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol
from uuid import UUID

from newsroom.domain.entities import GeneratedPostEntity
from newsroom.domain.enums import ApprovalStatus, EventCategory, TemplateType


def _utc_now() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True, slots=True)
class PublishedMediaResult:
    """Outcome of publishing a single image or multi-slide carousel to Instagram."""

    media_id: str
    is_carousel: bool
    slide_count: int
    dry_run: bool = False
    permalink: str | None = None
    published_at: datetime = field(default_factory=_utc_now)


@dataclass(frozen=True, slots=True)
class EditorialReviewRequest:
    """Payload delivered to the Telegram HITL editor for approve/queue/edit/reject."""

    post_id: UUID
    title: str
    category: EventCategory
    district: str
    neighborhood: str | None
    urgency_score: int
    explore_score: float
    template_type: TemplateType
    image_paths: list[Path]
    caption: str
    source_urls: list[str] = field(default_factory=list)
    is_breaking_override: bool = False
    next_slot_label: str | None = None
    video_path: Path | None = None
    review_notes: str | None = None


@dataclass(frozen=True, slots=True)
class DailyPublishStats:
    """Snapshot of today's publishing counts for quota & cooldown enforcement."""

    published_ai_today: int
    published_pharmacy_today: int
    category_counts_today: dict[EventCategory, int]
    last_published_at: datetime | None = None


class InstagramPublisherPort(Protocol):
    """Port for publishing rendered 1080x1350 visual assets to Instagram."""

    async def publish_single(self, image_url: str, caption: str) -> PublishedMediaResult:
        """Publish a single-image Instagram feed post."""
        ...

    async def publish_carousel(
        self, image_urls: Sequence[str], caption: str
    ) -> PublishedMediaResult:
        """Publish a multi-slide Instagram carousel (2 to 10 images)."""
        ...

    async def publish_post(self, image_urls: Sequence[str], caption: str) -> PublishedMediaResult:
        """Dispatch automatically to single-image or carousel publishing."""
        ...

    async def publish_story(self, image_url: str) -> PublishedMediaResult:
        """Publish a 9:16 (1080x1920) JPEG Instagram Story via `media_type=STORIES`."""
        ...

    async def publish_reel(
        self,
        video_url: str,
        caption: str,
        *,
        share_to_feed: bool = True,
        thumb_offset_ms: int = 1200,
    ) -> PublishedMediaResult:
        """Publish a 9:16 (1080x1920) MP4 Instagram Reel via `media_type=REELS`."""
        ...


class EditorialReviewPort(Protocol):
    """Port for delivering draft visual cards to a human editor (Telegram HITL)."""

    async def send_for_approval(self, request: EditorialReviewRequest) -> str:
        """Send rendered card preview(s) and interactive controls; return message reference ID."""
        ...

    async def notify_status(self, message: str) -> None:
        """Send an informational status update to the editorial chat."""
        ...


class PostRepositoryPort(Protocol):
    """Persistence port for generated posts, editorial approvals, and daily publish stats."""

    async def create_post(
        self,
        post: GeneratedPostEntity,
        *,
        category: EventCategory,
    ) -> GeneratedPostEntity:
        """Persist a newly generated post draft."""
        ...

    async def get_post(self, post_id: UUID) -> GeneratedPostEntity | None:
        """Retrieve a generated post by its UUID."""
        ...

    async def get_post_category(self, post_id: UUID) -> EventCategory:
        """Retrieve the event category associated with a generated post."""
        ...

    async def update_approval_status(
        self,
        post_id: UUID,
        status: ApprovalStatus,
    ) -> GeneratedPostEntity | None:
        """Transition a post's HITL approval status."""
        ...

    async def update_caption(self, post_id: UUID, new_caption: str) -> GeneratedPostEntity | None:
        """Update the Instagram caption after an editor edit."""
        ...

    async def update_rendered_media(
        self,
        post_id: UUID,
        *,
        rendered_image_path: str,
        template_type: TemplateType,
        template_payload: dict[str, object],
        caption: str | None = None,
    ) -> GeneratedPostEntity | None:
        """Update rendered PNG path(s), template metadata, and optional caption after regen."""
        ...

    async def mark_published(
        self,
        post_id: UUID,
        *,
        instagram_media_id: str,
        published_at: datetime | None = None,
    ) -> GeneratedPostEntity | None:
        """Record Instagram media ID, APPROVED status, and publication timestamp."""
        ...

    async def list_scheduled_posts(self, limit: int = 10) -> list[GeneratedPostEntity]:
        """Return posts currently in SCHEDULED status waiting for a publish slot."""
        ...

    async def get_today_publish_stats(
        self,
        *,
        since_utc: datetime,
    ) -> DailyPublishStats:
        """Compute today's published AI count, pharmacy count, category mix, and last publish."""
        ...
