"""Application use cases."""

from newsroom.application.use_cases.deduplication import (
    DeduplicationReport,
    SemanticDeduplicationUseCase,
    infer_initial_category,
)
from newsroom.application.use_cases.ingestion import (
    GenerateDailyPharmacyCardUseCase,
    GenerateUtilityOutageCardUseCase,
    IngestionReport,
    IngestNewsUseCase,
    build_article_scrapers_for_profile,
)

__all__ = [
    "DeduplicationReport",
    "GenerateDailyPharmacyCardUseCase",
    "GenerateUtilityOutageCardUseCase",
    "IngestNewsUseCase",
    "IngestionReport",
    "SemanticDeduplicationUseCase",
    "build_article_scrapers_for_profile",
    "infer_initial_category",
]
