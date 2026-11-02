"""Initial newsroom schema with pgvector HNSW index.

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-11-02 21:30:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects import postgresql

revision: str = "0001_initial_schema"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Create pgvector extension and core newsroom tables."""
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.create_table(
        "news_sources",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("name", sa.String(length=255), nullable=False),
        sa.Column("source_type", sa.String(length=50), nullable=False),
        sa.Column("base_url", sa.String(length=1024), nullable=False),
        sa.Column("trust_score", sa.Integer(), nullable=False, server_default="80"),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default="true"),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_news_sources")),
        sa.UniqueConstraint("name", name=op.f("uq_news_sources_name")),
    )
    op.create_index(
        op.f("ix_news_sources_source_type"),
        "news_sources",
        ["source_type"],
        unique=False,
    )

    op.create_table(
        "event_clusters",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("canonical_title", sa.String(length=512), nullable=False),
        sa.Column("category", sa.String(length=50), nullable=False),
        sa.Column("district", sa.String(length=120), nullable=False),
        sa.Column("neighborhood", sa.String(length=120), nullable=True),
        sa.Column("latitude", sa.Float(), nullable=True),
        sa.Column("longitude", sa.Float(), nullable=True),
        sa.Column("urgency_score", sa.Integer(), nullable=False, server_default="5"),
        sa.Column("status", sa.String(length=50), nullable=False, server_default="NEW"),
        sa.Column("first_seen_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_event_clusters")),
    )
    op.create_index(
        op.f("ix_event_clusters_category"), "event_clusters", ["category"], unique=False
    )
    op.create_index(
        op.f("ix_event_clusters_district"), "event_clusters", ["district"], unique=False
    )
    op.create_index(
        op.f("ix_event_clusters_neighborhood"),
        "event_clusters",
        ["neighborhood"],
        unique=False,
    )
    op.create_index(op.f("ix_event_clusters_status"), "event_clusters", ["status"], unique=False)
    op.create_index(
        op.f("ix_event_clusters_first_seen_at"),
        "event_clusters",
        ["first_seen_at"],
        unique=False,
    )

    op.create_table(
        "raw_articles",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("source_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("cluster_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("external_id", sa.String(length=512), nullable=False),
        sa.Column("title", sa.String(length=512), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("media_urls", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("embedding", Vector(1536), nullable=True),
        sa.Column("published_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("scraped_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["cluster_id"],
            ["event_clusters.id"],
            name=op.f("fk_raw_articles_cluster_id_event_clusters"),
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["source_id"],
            ["news_sources.id"],
            name=op.f("fk_raw_articles_source_id_news_sources"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_raw_articles")),
        sa.UniqueConstraint("external_id", name=op.f("uq_raw_articles_external_id")),
    )
    op.create_index(op.f("ix_raw_articles_source_id"), "raw_articles", ["source_id"], unique=False)
    op.create_index(
        op.f("ix_raw_articles_cluster_id"), "raw_articles", ["cluster_id"], unique=False
    )
    op.create_index(
        op.f("ix_raw_articles_external_id"),
        "raw_articles",
        ["external_id"],
        unique=True,
    )
    op.create_index(
        op.f("ix_raw_articles_scraped_at"), "raw_articles", ["scraped_at"], unique=False
    )
    op.execute(
        "CREATE INDEX ix_raw_articles_embedding_hnsw ON raw_articles "
        "USING hnsw (embedding vector_cosine_ops)"
    )

    op.create_table(
        "generated_posts",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("cluster_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("template_type", sa.String(length=50), nullable=False),
        sa.Column("template_payload", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("rendered_image_path", sa.String(length=1024), nullable=False),
        sa.Column("caption", sa.Text(), nullable=False),
        sa.Column("instagram_media_id", sa.String(length=255), nullable=True),
        sa.Column(
            "approval_status",
            sa.String(length=50),
            nullable=False,
            server_default="AUTO_APPROVED",
        ),
        sa.Column("published_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(
            ["cluster_id"],
            ["event_clusters.id"],
            name=op.f("fk_generated_posts_cluster_id_event_clusters"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_generated_posts")),
        sa.UniqueConstraint(
            "instagram_media_id", name=op.f("uq_generated_posts_instagram_media_id")
        ),
    )
    op.create_index(
        op.f("ix_generated_posts_cluster_id"),
        "generated_posts",
        ["cluster_id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_generated_posts_template_type"),
        "generated_posts",
        ["template_type"],
        unique=False,
    )
    op.create_index(
        op.f("ix_generated_posts_approval_status"),
        "generated_posts",
        ["approval_status"],
        unique=False,
    )

    op.create_table(
        "post_metrics",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("post_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("impressions", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("reach", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("likes", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("comments", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("saves", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("shares", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("engagement_rate", sa.Float(), nullable=False, server_default="0.0"),
        sa.Column("collected_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["post_id"],
            ["generated_posts.id"],
            name=op.f("fk_post_metrics_post_id_generated_posts"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_post_metrics")),
    )
    op.create_index(op.f("ix_post_metrics_post_id"), "post_metrics", ["post_id"], unique=False)
    op.create_index(
        op.f("ix_post_metrics_collected_at"),
        "post_metrics",
        ["collected_at"],
        unique=False,
    )


def downgrade() -> None:
    """Drop core newsroom tables."""
    op.drop_table("post_metrics")
    op.drop_table("generated_posts")
    op.drop_index("ix_raw_articles_embedding_hnsw", table_name="raw_articles")
    op.drop_table("raw_articles")
    op.drop_table("event_clusters")
    op.drop_table("news_sources")
