"""Application use cases."""

from newsroom.application.use_cases.autonomous_cycle import (
    AutonomousSlotReport,
    ClusterQueuePort,
    RunEditorialSlotUseCase,
    build_outage_caption,
    build_pharmacy_caption,
)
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
from newsroom.application.use_cases.publishing import (
    EditorialPublishingUseCase,
    ScheduledDrainReport,
    SubmissionOutcome,
)
from newsroom.domain.rules import infer_initial_category

__all__ = [
    "AutonomousSlotReport",
    "ClusterQueuePort",
    "DeduplicationReport",
    "EditorialPublishingUseCase",
    "GenerateDailyPharmacyCardUseCase",
    "GenerateUtilityOutageCardUseCase",
    "IngestNewsUseCase",
    "IngestionReport",
    "ProducePostFromClusterUseCase",
    "ProducedPostPackage",
    "RunEditorialSlotUseCase",
    "ScheduledDrainReport",
    "SemanticDeduplicationUseCase",
    "SubmissionOutcome",
    "build_article_scrapers_for_profile",
    "build_outage_caption",
    "build_pharmacy_caption",
    "infer_initial_category",
]
