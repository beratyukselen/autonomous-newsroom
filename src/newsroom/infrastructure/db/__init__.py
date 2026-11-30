"""Database infrastructure package."""

from newsroom.infrastructure.db.base import Base
from newsroom.infrastructure.db.json_state_repository import JsonFilePostRepository
from newsroom.infrastructure.db.models import (
    EventClusterModel,
    GeneratedPostModel,
    NewsSourceModel,
    PostMetricModel,
    RawArticleModel,
)
from newsroom.infrastructure.db.post_repository import (
    InMemoryPostRepository,
    SqlAlchemyPostRepository,
)
from newsroom.infrastructure.db.repositories import SqlAlchemyIngestionRepository
from newsroom.infrastructure.db.session import AsyncSessionLocal, engine, get_db_session
from newsroom.infrastructure.db.vector_repository import SqlAlchemyVectorClusterRepository

__all__ = [
    "AsyncSessionLocal",
    "Base",
    "EventClusterModel",
    "GeneratedPostModel",
    "InMemoryPostRepository",
    "JsonFilePostRepository",
    "NewsSourceModel",
    "PostMetricModel",
    "RawArticleModel",
    "SqlAlchemyIngestionRepository",
    "SqlAlchemyPostRepository",
    "SqlAlchemyVectorClusterRepository",
    "engine",
    "get_db_session",
]
