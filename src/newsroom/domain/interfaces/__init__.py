"""Domain port interfaces."""

from newsroom.domain.interfaces.renderer import CardRendererPort
from newsroom.domain.interfaces.repositories import (
    EventClusterRepositoryPort,
    NewsSourceRepositoryPort,
)
from newsroom.domain.interfaces.scrapers import (
    ArticleFeedScraperPort,
    PharmacyDutyScraperPort,
    ScrapedArticleData,
    UtilityOutageScraperPort,
)
from newsroom.domain.interfaces.vision import CropResult, FocusStrategy, SmartCropperPort

__all__ = [
    "ArticleFeedScraperPort",
    "CardRendererPort",
    "CropResult",
    "EventClusterRepositoryPort",
    "FocusStrategy",
    "NewsSourceRepositoryPort",
    "PharmacyDutyScraperPort",
    "ScrapedArticleData",
    "SmartCropperPort",
    "UtilityOutageScraperPort",
]
