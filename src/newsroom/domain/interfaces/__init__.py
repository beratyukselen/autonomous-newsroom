"""Domain port interfaces."""

from newsroom.domain.interfaces.ai import (
    EmbeddingProviderPort,
    ImageGeneratorPort,
    LLMCallResult,
    LLMOpsTracerPort,
    SimilarityMatch,
    StructuredLLMClientPort,
    VectorClusterRepositoryPort,
)
from newsroom.domain.interfaces.publishers import (
    DailyPublishStats,
    EditorialReviewPort,
    EditorialReviewRequest,
    InstagramPublisherPort,
    PostRepositoryPort,
    PublishedMediaResult,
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
    "DailyPublishStats",
    "EditorialReviewPort",
    "EditorialReviewRequest",
    "EmbeddingProviderPort",
    "EventClusterRepositoryPort",
    "FocusStrategy",
    "ImageGeneratorPort",
    "InstagramPublisherPort",
    "LLMCallResult",
    "LLMOpsTracerPort",
    "NewsSourceRepositoryPort",
    "PharmacyDutyScraperPort",
    "PostRepositoryPort",
    "PublishedMediaResult",
    "RawArticleIngestionRepositoryPort",
    "ScrapedArticleData",
    "SimilarityMatch",
    "SmartCropperPort",
    "StructuredLLMClientPort",
    "UtilityOutageScraperPort",
    "VectorClusterRepositoryPort",
]
