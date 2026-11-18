"""Domain port interfaces."""

from newsroom.domain.interfaces.ai import (
    EmbeddingProviderPort,
    SimilarityMatch,
    VectorClusterRepositoryPort,
)
from newsroom.domain.interfaces.renderer import CardRendererPort
from newsroom.domain.interfaces.repositories import (
    EventClusterRepositoryPort,
    NewsSourceRepositoryPort,
    RawArticleIngestionRepositoryPort,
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
    "EmbeddingProviderPort",
    "EventClusterRepositoryPort",
    "FocusStrategy",
    "NewsSourceRepositoryPort",
    "PharmacyDutyScraperPort",
    "RawArticleIngestionRepositoryPort",
    "ScrapedArticleData",
    "SimilarityMatch",
    "SmartCropperPort",
    "UtilityOutageScraperPort",
    "VectorClusterRepositoryPort",
]
