"""Celery background tasks powering the 24/7 Autonomous Newsroom pipeline."""

import asyncio
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from newsroom.application.use_cases import (
    EditorialPublishingUseCase,
    IngestNewsUseCase,
    ProducePostFromClusterUseCase,
    RunEditorialSlotUseCase,
    SemanticDeduplicationUseCase,
    build_outage_caption,
    build_pharmacy_caption,
)
from newsroom.core.config import get_settings
from newsroom.domain.entities import EventClusterEntity
from newsroom.domain.enums import ClusterStatus, EventCategory, TemplateType
from newsroom.infrastructure.ai import (
    NewsroomMultiAgentGraph,
    create_embedding_provider,
    create_llm_client,
    create_llmops_tracer,
)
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
from newsroom.infrastructure.vision import create_image_generator
from newsroom.workers.celery_app import celery_app


async def _run_news_ingestion(profile_id: str | None = None) -> dict[str, Any]:
    """Scrape active sources and immediately deduplicate any newly inserted articles."""
    settings = get_settings()
    profile = settings.load_tenant_profile(profile_id)
    async with AsyncSessionLocal() as session:
        repo = SqlAlchemyIngestionRepository(session)
        ingest_uc = IngestNewsUseCase(repository=repo)
        report = await ingest_uc.execute(profile)
        result: dict[str, Any] = asdict(report)

        if report.articles_inserted > 0:
            embedder = create_embedding_provider(settings)
            vec_repo = SqlAlchemyVectorClusterRepository(session)
            dedup_uc = SemanticDeduplicationUseCase(repository=vec_repo, embedder=embedder)
            dedup_report = await dedup_uc.execute(profile, batch_limit=50)
            result["deduplication"] = asdict(dedup_report)

        return result


async def _run_pharmacy_card(
    profile_id: str | None = None,
    output_dir: str = "output/daily",
) -> dict[str, Any]:
    """Scrape live on-duty pharmacies, render card, and submit to publishing workflow."""
    settings = get_settings()
    profile = settings.load_tenant_profile(profile_id)
    district = profile.region.primary_district
    scraper = GaziantepPharmacyScraper()
    payload = await scraper.fetch_duty_card(district=district)

    date_slug = datetime.now(ZoneInfo(profile.timezone)).strftime("%Y%m%d")
    renderer = PlaywrightCardRenderer()
    paths = await renderer.render_card(
        payload=payload,
        output_dir=Path(output_dir),
        filename_prefix=f"{profile.profile_id}_pharmacy_{date_slug}",
    )

    caption = build_pharmacy_caption(
        profile,
        date_label=payload.duty_start_label,
        pharmacy_count=len(payload.pharmacies),
    )

    async with AsyncSessionLocal() as session:
        vec_repo = SqlAlchemyVectorClusterRepository(session)
        cluster = await vec_repo.create_standalone_cluster(
            EventClusterEntity(
                canonical_title=f"{payload.duty_start_label} — {district} Nöbetçi Eczaneler",
                category=EventCategory.ECZANE,
                district=district,
                urgency_score=7,
                status=ClusterStatus.PENDING_APPROVAL,
            )
        )
        post_repo = SqlAlchemyPostRepository(session)
        pub_uc = EditorialPublishingUseCase(
            profile=profile,
            repository=post_repo,
            reviewer=create_telegram_notifier(settings),
            publisher=create_instagram_publisher(settings),
            public_media_base_url=settings.public_media_base_url,
            renderer=renderer,
        )
        outcome = await pub_uc.submit_post(
            cluster_id=cluster.id,
            title=cluster.canonical_title,
            category=EventCategory.ECZANE,
            template_type=TemplateType.PHARMACY_DUTY,
            rendered_paths=paths,
            caption=caption,
            district=district,
            urgency_score=7,
            source_urls=["https://www.gaziantepeo.org.tr/nobetci-eczaneler"],
            template_payload={"card_payload": payload.model_dump(mode="json")},
        )
        return {
            "paths": [str(p) for p in paths],
            "post_id": str(outcome.post_id),
            "approval_status": outcome.approval_status.value,
            "published_media_id": (
                outcome.published_result.media_id if outcome.published_result else None
            ),
            "telegram_message_id": outcome.telegram_message_id,
        }


async def _run_utility_outage_check(
    profile_id: str | None = None,
    output_dir: str = "output/daily",
) -> dict[str, Any]:
    """Check active GASKİ water outages, render card(s), and route to Telegram if active."""
    settings = get_settings()
    profile = settings.load_tenant_profile(profile_id)
    district = profile.region.primary_district
    scraper = GaskiWaterOutageScraper()
    payload = await scraper.fetch_outage_card(district=district)
    if payload is None:
        return {"active_outages": 0, "paths": []}

    date_slug = datetime.now(ZoneInfo(profile.timezone)).strftime("%Y%m%d")
    renderer = PlaywrightCardRenderer()
    paths = await renderer.render_card(
        payload=payload,
        output_dir=Path(output_dir),
        filename_prefix=f"{profile.profile_id}_outage_{payload.utility_kind.lower()}_{date_slug}",
    )
    caption = build_outage_caption(
        profile,
        utility_kind=payload.utility_kind,
        date_label=payload.date_label,
        outage_count=len(payload.outages),
    )

    async with AsyncSessionLocal() as session:
        vec_repo = SqlAlchemyVectorClusterRepository(session)
        cat = (
            EventCategory.SU_KESINTISI
            if payload.utility_kind.upper() == "SU"
            else EventCategory.ELEKTRIK
        )
        cluster = await vec_repo.create_standalone_cluster(
            EventClusterEntity(
                canonical_title=f"{payload.date_label} — {district} {payload.source_name} Kesinti",
                category=cat,
                district=district,
                urgency_score=8,
                status=ClusterStatus.PENDING_APPROVAL,
            )
        )
        post_repo = SqlAlchemyPostRepository(session)
        pub_uc = EditorialPublishingUseCase(
            profile=profile,
            repository=post_repo,
            reviewer=create_telegram_notifier(settings),
            publisher=create_instagram_publisher(settings),
            public_media_base_url=settings.public_media_base_url,
            renderer=renderer,
        )
        outcome = await pub_uc.submit_post(
            cluster_id=cluster.id,
            title=cluster.canonical_title,
            category=cat,
            template_type=TemplateType.POWER_OUTAGE,
            rendered_paths=paths,
            caption=caption,
            district=district,
            urgency_score=8,
            source_urls=["https://gaski.gov.tr/"],
            template_payload={"card_payload": payload.model_dump(mode="json")},
        )
        return {
            "active_outages": len(payload.outages),
            "paths": [str(p) for p in paths],
            "post_id": str(outcome.post_id),
            "approval_status": outcome.approval_status.value,
            "published_media_id": (
                outcome.published_result.media_id if outcome.published_result else None
            ),
            "telegram_message_id": outcome.telegram_message_id,
        }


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


async def _run_editorial_slot(
    profile_id: str | None = None,
    max_posts: int = 1,
    output_dir: str = "output/generated",
) -> dict[str, Any]:
    """Run one scheduled AI editorial slot: top Explore cluster -> LangGraph -> Telegram HITL."""
    settings = get_settings()
    profile = settings.load_tenant_profile(profile_id)
    llm_client = create_llm_client(settings)
    image_gen = create_image_generator(settings)
    tracer = create_llmops_tracer(settings)
    renderer = PlaywrightCardRenderer()

    graph = NewsroomMultiAgentGraph(
        llm_client=llm_client,
        image_generator=image_gen,
        tracer=tracer,
    )
    producer = ProducePostFromClusterUseCase(graph=graph, renderer=renderer)

    async with AsyncSessionLocal() as session:
        cluster_repo = SqlAlchemyVectorClusterRepository(session)
        post_repo = SqlAlchemyPostRepository(session)
        pub_uc = EditorialPublishingUseCase(
            profile=profile,
            repository=post_repo,
            reviewer=create_telegram_notifier(settings),
            publisher=create_instagram_publisher(settings),
            public_media_base_url=settings.public_media_base_url,
            renderer=renderer,
            llm_client=llm_client,
            image_generator=image_gen,
        )
        slot_uc = RunEditorialSlotUseCase(
            cluster_queue=cluster_repo,
            producer=producer,
            publisher_workflow=pub_uc,
        )
        report = await slot_uc.execute(
            profile,
            max_posts=max_posts,
            output_dir=Path(output_dir),
        )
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
    """Celery task: scrape all active tenant feeds, persist new articles, and deduplicate."""
    return asyncio.run(_run_news_ingestion(profile_id=profile_id))


@celery_app.task(name="newsroom.deduplicate_articles")  # type: ignore[untyped-decorator]
def deduplicate_articles_task(
    profile_id: str | None = None,
    batch_limit: int = 50,
) -> dict[str, Any]:
    """Celery task: embed unclustered articles and cluster duplicates via pgvector."""
    return asyncio.run(_run_semantic_deduplication(profile_id=profile_id, batch_limit=batch_limit))


@celery_app.task(name="newsroom.run_editorial_slot")  # type: ignore[untyped-decorator]
def run_editorial_slot_task(
    profile_id: str | None = None,
    max_posts: int = 1,
    output_dir: str = "output/generated",
) -> dict[str, Any]:
    """Celery task: pick top Explore cluster, run 3-Agent LangGraph, and send to Telegram HITL."""
    return asyncio.run(
        _run_editorial_slot(
            profile_id=profile_id,
            max_posts=max_posts,
            output_dir=output_dir,
        )
    )


@celery_app.task(name="newsroom.generate_daily_pharmacy_card")  # type: ignore[untyped-decorator]
def generate_daily_pharmacy_card_task(
    profile_id: str | None = None,
    output_dir: str = "output/daily",
) -> dict[str, Any]:
    """Celery task: fetch today's on-duty pharmacies, render PNG, and publish/send to Telegram."""
    return asyncio.run(_run_pharmacy_card(profile_id=profile_id, output_dir=output_dir))


@celery_app.task(name="newsroom.check_utility_outages")  # type: ignore[untyped-decorator]
def check_utility_outages_task(
    profile_id: str | None = None,
    output_dir: str = "output/daily",
) -> dict[str, Any]:
    """Celery task: check active GASKİ outages, render card(s), and send to Telegram if active."""
    return asyncio.run(_run_utility_outage_check(profile_id=profile_id, output_dir=output_dir))


@celery_app.task(name="newsroom.publish_scheduled_posts")  # type: ignore[untyped-decorator]
def publish_scheduled_posts_task(profile_id: str | None = None) -> dict[str, Any]:
    """Celery task: drain approved SCHEDULED posts under daily quota & cooldown rules."""
    return asyncio.run(_run_scheduled_publisher(profile_id=profile_id))
