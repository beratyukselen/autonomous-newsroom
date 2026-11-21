"""Celery background tasks for scheduled news ingestion and routine visual card generation."""

import asyncio
from dataclasses import asdict
from pathlib import Path
from typing import Any

from newsroom.application.use_cases import (
    EditorialPublishingUseCase,
    GenerateDailyPharmacyCardUseCase,
    GenerateUtilityOutageCardUseCase,
    IngestNewsUseCase,
    SemanticDeduplicationUseCase,
)
from newsroom.core.config import get_settings
from newsroom.infrastructure.ai import create_embedding_provider
from newsroom.infrastructure.db import (
    AsyncSessionLocal,
    SqlAlchemyIngestionRepository,
    SqlAlchemyPostRepository,
    SqlAlchemyVectorClusterRepository,
)
from newsroom.infrastructure.publishers import (
    create_instagram_publisher,
    create_telegram_notifier,
)
from newsroom.infrastructure.renderer import PlaywrightCardRenderer
from newsroom.infrastructure.scrapers import (
    GaskiWaterOutageScraper,
    GaziantepPharmacyScraper,
)
from newsroom.workers.celery_app import celery_app


async def _run_news_ingestion(profile_id: str | None = None) -> dict[str, Any]:
    settings = get_settings()
    profile = settings.load_tenant_profile(profile_id)
    async with AsyncSessionLocal() as session:
        repo = SqlAlchemyIngestionRepository(session)
        use_case = IngestNewsUseCase(repository=repo)
        report = await use_case.execute(profile)
        return asdict(report)


async def _run_pharmacy_card(
    profile_id: str | None = None,
    output_dir: str = "output/daily",
) -> list[str]:
    settings = get_settings()
    profile = settings.load_tenant_profile(profile_id)
    use_case = GenerateDailyPharmacyCardUseCase(
        scraper=GaziantepPharmacyScraper(),
        renderer=PlaywrightCardRenderer(),
    )
    paths = await use_case.execute(profile, output_dir=Path(output_dir))
    return [str(p) for p in paths]


async def _run_utility_outage_check(
    profile_id: str | None = None,
    output_dir: str = "output/daily",
) -> list[str]:
    settings = get_settings()
    profile = settings.load_tenant_profile(profile_id)
    use_case = GenerateUtilityOutageCardUseCase(
        scraper=GaskiWaterOutageScraper(),
        renderer=PlaywrightCardRenderer(),
    )
    paths = await use_case.execute(profile, output_dir=Path(output_dir))
    return [str(p) for p in paths]


async def _run_semantic_deduplication(
    profile_id: str | None = None,
    batch_limit: int = 50,
) -> dict[str, Any]:
    settings = get_settings()
    profile = settings.load_tenant_profile(profile_id)
    embedder = create_embedding_provider(settings)
    async with AsyncSessionLocal() as session:
        repo = SqlAlchemyVectorClusterRepository(session)
        use_case = SemanticDeduplicationUseCase(repository=repo, embedder=embedder)
        report = await use_case.execute(profile, batch_limit=batch_limit)
        return asdict(report)


async def _run_scheduled_publisher(profile_id: str | None = None) -> dict[str, Any]:
    settings = get_settings()
    profile = settings.load_tenant_profile(profile_id)
    async with AsyncSessionLocal() as session:
        repo = SqlAlchemyPostRepository(session)
        use_case = EditorialPublishingUseCase(
            profile=profile,
            repository=repo,
            reviewer=create_telegram_notifier(settings),
            publisher=create_instagram_publisher(settings),
            public_media_base_url=settings.public_media_base_url,
        )
        report = await use_case.publish_due_scheduled_posts()
        return asdict(report)


@celery_app.task(name="newsroom.ingest_news_feeds")  # type: ignore[untyped-decorator]
def ingest_news_feeds_task(profile_id: str | None = None) -> dict[str, Any]:
    """Celery task: scrape all active tenant feeds and persist new articles."""
    return asyncio.run(_run_news_ingestion(profile_id=profile_id))


@celery_app.task(name="newsroom.deduplicate_articles")  # type: ignore[untyped-decorator]
def deduplicate_articles_task(
    profile_id: str | None = None,
    batch_limit: int = 50,
) -> dict[str, Any]:
    """Celery task: embed unclustered articles and cluster duplicates via pgvector."""
    return asyncio.run(_run_semantic_deduplication(profile_id=profile_id, batch_limit=batch_limit))


@celery_app.task(name="newsroom.generate_daily_pharmacy_card")  # type: ignore[untyped-decorator]
def generate_daily_pharmacy_card_task(
    profile_id: str | None = None,
    output_dir: str = "output/daily",
) -> list[str]:
    """Celery task: fetch today's on-duty pharmacies and render 1080x1350 PNG."""
    return asyncio.run(_run_pharmacy_card(profile_id=profile_id, output_dir=output_dir))


@celery_app.task(name="newsroom.check_utility_outages")  # type: ignore[untyped-decorator]
def check_utility_outages_task(
    profile_id: str | None = None,
    output_dir: str = "output/daily",
) -> list[str]:
    """Celery task: check active GASKİ outages and render card(s) if present."""
    return asyncio.run(_run_utility_outage_check(profile_id=profile_id, output_dir=output_dir))


@celery_app.task(name="newsroom.publish_scheduled_posts")  # type: ignore[untyped-decorator]
def publish_scheduled_posts_task(profile_id: str | None = None) -> dict[str, Any]:
    """Celery task: drain approved SCHEDULED posts under daily quota & cooldown rules."""
    return asyncio.run(_run_scheduled_publisher(profile_id=profile_id))
