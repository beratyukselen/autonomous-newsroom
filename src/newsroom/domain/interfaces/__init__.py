"""Domain port interfaces."""

from newsroom.domain.interfaces.renderer import CardRendererPort
from newsroom.domain.interfaces.repositories import (
    EventClusterRepositoryPort,
    NewsSourceRepositoryPort,
)

__all__ = [
    "CardRendererPort",
    "EventClusterRepositoryPort",
    "NewsSourceRepositoryPort",
]
