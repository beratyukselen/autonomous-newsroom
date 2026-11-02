"""Domain port interfaces."""

from newsroom.domain.interfaces.repositories import (
    EventClusterRepositoryPort,
    NewsSourceRepositoryPort,
)

__all__ = [
    "EventClusterRepositoryPort",
    "NewsSourceRepositoryPort",
]
