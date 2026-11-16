"""Domain port interfaces."""

from newsroom.domain.interfaces.renderer import CardRendererPort
from newsroom.domain.interfaces.repositories import (
    EventClusterRepositoryPort,
    NewsSourceRepositoryPort,
)
from newsroom.domain.interfaces.vision import CropResult, FocusStrategy, SmartCropperPort

__all__ = [
    "CardRendererPort",
    "CropResult",
    "EventClusterRepositoryPort",
    "FocusStrategy",
    "NewsSourceRepositoryPort",
    "SmartCropperPort",
]
