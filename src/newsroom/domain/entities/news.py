"""Pure domain entities representing newsroom core models."""

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

from newsroom.domain.enums import (
    ApprovalStatus,
    ClusterStatus,
    EventCategory,
    SourceType,
    TemplateType,
)


def _utc_now() -> datetime:
    return datetime.now(UTC)


@dataclass(slots=True)
class NewsSourceEntity:
    """Represents an external news or official utility source."""

    name: str
    source_type: SourceType
    base_url: str
    trust_score: int = 80
    is_active: bool = True
    id: UUID = field(default_factory=uuid4)


@dataclass(slots=True)
class RawArticleEntity:
    """Represents a raw scraped article or social media post before clustering."""

    source_id: UUID
    external_id: str
    title: str
    content: str
    media_urls: list[str] = field(default_factory=list)
    source_name: str | None = None
    url: str | None = None
    embedding: list[float] | None = None
    cluster_id: UUID | None = None
    published_at: datetime = field(default_factory=_utc_now)
    scraped_at: datetime = field(default_factory=_utc_now)
    id: UUID = field(default_factory=uuid4)


@dataclass(slots=True)
class EventClusterEntity:
    """Represents a deduplicated real-world news event synthesized from raw articles."""

    canonical_title: str
    category: EventCategory
    district: str
    neighborhood: str | None = None
    latitude: float | None = None
    longitude: float | None = None
    urgency_score: int = 5
    status: ClusterStatus = ClusterStatus.NEW
    first_seen_at: datetime = field(default_factory=_utc_now)
    updated_at: datetime = field(default_factory=_utc_now)
    id: UUID = field(default_factory=uuid4)


@dataclass(slots=True)
class GeneratedPostEntity:
    """Represents a rendered 1080x1350 visual card and Instagram caption."""

    cluster_id: UUID
    template_type: TemplateType
    template_payload: dict[str, Any]
    rendered_image_path: str
    caption: str
    approval_status: ApprovalStatus = ApprovalStatus.AUTO_APPROVED
    instagram_media_id: str | None = None
    published_at: datetime | None = None
    id: UUID = field(default_factory=uuid4)


@dataclass(slots=True)
class PostMetricEntity:
    """Represents Instagram Graph Insights metrics collected for a published post."""

    post_id: UUID
    impressions: int = 0
    reach: int = 0
    likes: int = 0
    comments: int = 0
    saves: int = 0
    shares: int = 0
    engagement_rate: float = 0.0
    collected_at: datetime = field(default_factory=_utc_now)
    id: UUID = field(default_factory=uuid4)
