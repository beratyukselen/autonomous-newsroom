"""Application use cases."""

from newsroom.application.use_cases.deduplication import (
    DeduplicationReport,
    SemanticDeduplicationUseCase,
)
from newsroom.application.use_cases.editorial_pipeline import (
    ProducedPostPackage,
    ProducePostFromClusterUseCase,
)
from newsroom.application.use_cases.ingestion import (
    GenerateDailyPharmacyCardUseCase,
    GenerateUtilityOutageCardUseCase,
    IngestionReport,
    IngestNewsUseCase,
    build_article_scrapers_for_profile,
)
from newsroom.domain.rules import infer_initial_category

__all__ = [
    "DeduplicationReport",
    "GenerateDailyPharmacyCardUseCase",
    "GenerateUtilityOutageCardUseCase",
    "IngestNewsUseCase",
    "IngestionReport",
    "ProducePostFromClusterUseCase",
    "ProducedPostPackage",
    "SemanticDeduplicationUseCase",
    "build_article_scrapers_for_profile",
    "infer_initial_category",
]
