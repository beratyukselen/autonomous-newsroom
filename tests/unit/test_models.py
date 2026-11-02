"""Unit tests verifying SQLAlchemy 2.0 ORM schema metadata."""

from newsroom.infrastructure.db import Base


def test_sqlalchemy_metadata_tables_registered() -> None:
    expected_tables = {
        "news_sources",
        "raw_articles",
        "event_clusters",
        "generated_posts",
        "post_metrics",
    }
    assert set(Base.metadata.tables.keys()) == expected_tables


def test_raw_articles_has_embedding_column() -> None:
    raw_articles = Base.metadata.tables["raw_articles"]
    assert "embedding" in raw_articles.c
    assert "media_urls" in raw_articles.c
    assert "cluster_id" in raw_articles.c
