"""SQLAlchemy 2.0 ORM models matching the Newsroom ER diagram."""

from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.dialects.postgresql import UUID as PG_UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from newsroom.infrastructure.db.base import Base


def _utc_now() -> datetime:
    return datetime.now(UTC)


class NewsSourceModel(Base):
    """ORM model for `news_sources` table."""

    __tablename__ = "news_sources"

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True, default=uuid4)
    name: Mapped[str] = mapped_column(String(255), nullable=False, unique=True)
    source_type: Mapped[str] = mapped_column(String(50), nullable=False, index=True)
    base_url: Mapped[str] = mapped_column(String(1024), nullable=False)
    trust_score: Mapped[int] = mapped_column(Integer, nullable=False, default=80)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)

    raw_articles: Mapped[list["RawArticleModel"]] = relationship(
        back_populates="source", cascade="all, delete-orphan"
    )


class EventClusterModel(Base):
    """ORM model for `event_clusters` table."""

    __tablename__ = "event_clusters"

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True, default=uuid4)
    canonical_title: Mapped[str] = mapped_column(String(512), nullable=False)
    category: Mapped[str] = mapped_column(String(50), nullable=False, index=True)
    district: Mapped[str] = mapped_column(String(120), nullable=False, index=True)
    neighborhood: Mapped[str | None] = mapped_column(String(120), nullable=True, index=True)
    latitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    longitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    urgency_score: Mapped[int] = mapped_column(Integer, nullable=False, default=5)
    status: Mapped[str] = mapped_column(String(50), nullable=False, default="NEW", index=True)
    first_seen_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now, index=True
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utc_now,
        onupdate=_utc_now,
    )

    raw_articles: Mapped[list["RawArticleModel"]] = relationship(back_populates="cluster")
    generated_posts: Mapped[list["GeneratedPostModel"]] = relationship(
        back_populates="cluster", cascade="all, delete-orphan"
    )


class RawArticleModel(Base):
    """ORM model for `raw_articles` table with pgvector embedding column."""

    __tablename__ = "raw_articles"

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True, default=uuid4)
    source_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("news_sources.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    cluster_id: Mapped[UUID | None] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("event_clusters.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    external_id: Mapped[str] = mapped_column(String(512), nullable=False, unique=True, index=True)
    title: Mapped[str] = mapped_column(String(512), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    media_urls: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    embedding: Mapped[Any] = mapped_column(Vector(1536), nullable=True)
    published_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )
    scraped_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now, index=True
    )

    source: Mapped["NewsSourceModel"] = relationship(back_populates="raw_articles")
    cluster: Mapped["EventClusterModel | None"] = relationship(back_populates="raw_articles")


class GeneratedPostModel(Base):
    """ORM model for `generated_posts` table."""

    __tablename__ = "generated_posts"

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True, default=uuid4)
    cluster_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("event_clusters.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    template_type: Mapped[str] = mapped_column(String(50), nullable=False, index=True)
    template_payload: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    rendered_image_path: Mapped[str] = mapped_column(String(1024), nullable=False)
    caption: Mapped[str] = mapped_column(Text, nullable=False)
    instagram_media_id: Mapped[str | None] = mapped_column(String(255), nullable=True, unique=True)
    approval_status: Mapped[str] = mapped_column(
        String(50), nullable=False, default="AUTO_APPROVED", index=True
    )
    published_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    cluster: Mapped["EventClusterModel"] = relationship(back_populates="generated_posts")
    metrics: Mapped[list["PostMetricModel"]] = relationship(
        back_populates="post", cascade="all, delete-orphan"
    )


class PostMetricModel(Base):
    """ORM model for `post_metrics` table."""

    __tablename__ = "post_metrics"

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True, default=uuid4)
    post_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("generated_posts.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    impressions: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    reach: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    likes: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    comments: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    saves: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    shares: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    engagement_rate: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    collected_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now, index=True
    )

    post: Mapped["GeneratedPostModel"] = relationship(back_populates="metrics")
