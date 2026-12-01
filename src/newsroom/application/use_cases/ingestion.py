"""Application use cases orchestrating Phase 2 ingestion and routine card generation."""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import structlog

from newsroom.core.config import TenantProfile
from newsroom.domain.interfaces import (
    ArticleFeedScraperPort,
    CardRendererPort,
    PharmacyDutyScraperPort,
    RawArticleIngestionRepositoryPort,
    UtilityOutageScraperPort,
)
from newsroom.infrastructure.scrapers import (
    HtmlListingScraper,
    MultiSourceIngestionOrchestrator,
    RssFeedScraper,
    SahinbeyMunicipalityScraper,
)

logger = structlog.get_logger(__name__)
ISTANBUL_TZ = ZoneInfo("Europe/Istanbul")


@dataclass(frozen=True, slots=True)
class IngestionReport:
    """Summary metrics returned after a multi-source news ingestion cycle."""

    profile_id: str
    sources_polled: int
    articles_fetched: int
    articles_inserted: int
    duplicates_skipped: int


def build_article_scrapers_for_profile(
    profile: TenantProfile,
    max_items_per_source: int = 15,
) -> list[ArticleFeedScraperPort]:
    """Instantiate active RSS and municipal scrapers from a tenant YAML profile."""
    scrapers: list[ArticleFeedScraperPort] = []
    for src in profile.sources:
        if not src.get("is_active", True):
            continue
        source_type = str(src.get("source_type", "")).upper()
        name = str(src.get("name", ""))
        base_url = str(src.get("base_url", ""))
        if not name or not base_url:
            continue

        if source_type == "RSS":
            scrapers.append(
                RssFeedScraper(
                    source_name=name,
                    feed_url=base_url,
                    max_items=max_items_per_source,
                )
            )
        elif source_type == "SCRAPER" and "sahinbey.bel.tr" in base_url.lower():
            scrapers.append(
                SahinbeyMunicipalityScraper(
                    listing_url=base_url,
                    source_name=name,
                    max_items=max_items_per_source,
                )
            )
        elif (
            source_type == "SCRAPER" and str(src.get("scraper_kind", "")).upper() == "HTML_LISTING"
        ):
            scrapers.append(
                HtmlListingScraper(
                    source_name=name,
                    listing_url=base_url,
                    container_selector=str(src.get("container_selector", "main")),
                    href_contains=(str(src["href_contains"]) if src.get("href_contains") else None),
                    max_items=max_items_per_source,
                )
            )
    return scrapers


class IngestNewsUseCase:
    """Collects latest articles across all active tenant sources and persists new items."""

    def __init__(
        self,
        repository: RawArticleIngestionRepositoryPort,
        scrapers: list[ArticleFeedScraperPort] | None = None,
    ) -> None:
        self.repository = repository
        self._explicit_scrapers = scrapers

    async def execute(self, profile: TenantProfile) -> IngestionReport:
        """Run fault-tolerant multi-source collection and idempotent database persistence."""
        scrapers = (
            self._explicit_scrapers
            if self._explicit_scrapers is not None
            else build_article_scrapers_for_profile(profile)
        )
        source_ids = await self.repository.sync_sources(profile.sources)

        orchestrator = MultiSourceIngestionOrchestrator(scrapers)
        fetched = await orchestrator.collect_all()
        inserted = await self.repository.insert_new_articles(source_ids, fetched)
        skipped = max(0, len(fetched) - inserted)

        report = IngestionReport(
            profile_id=profile.profile_id,
            sources_polled=len(scrapers),
            articles_fetched=len(fetched),
            articles_inserted=inserted,
            duplicates_skipped=skipped,
        )
        logger.info(
            "ingestion.cycle_completed",
            profile_id=report.profile_id,
            sources_polled=report.sources_polled,
            articles_fetched=report.articles_fetched,
            articles_inserted=report.articles_inserted,
            duplicates_skipped=report.duplicates_skipped,
        )
        return report


class GenerateDailyPharmacyCardUseCase:
    """Scrapes live on-duty pharmacies for the tenant's primary district and renders PNG."""

    def __init__(
        self,
        scraper: PharmacyDutyScraperPort,
        renderer: CardRendererPort,
    ) -> None:
        self.scraper = scraper
        self.renderer = renderer

    async def execute(
        self,
        profile: TenantProfile,
        output_dir: Path = Path("output/daily"),
    ) -> list[Path]:
        """Fetch live pharmacies and render today's 1080x1350 card."""
        district = profile.region.primary_district
        payload = await self.scraper.fetch_duty_card(district=district)
        date_slug = datetime.now(ISTANBUL_TZ).strftime("%Y%m%d")
        prefix = f"{profile.profile_id}_pharmacy_{date_slug}"
        return await self.renderer.render_card(
            payload=payload,
            output_dir=output_dir,
            filename_prefix=prefix,
        )


class GenerateUtilityOutageCardUseCase:
    """Checks official utility outages and renders 1080x1350 card(s) only if active."""

    def __init__(
        self,
        scraper: UtilityOutageScraperPort,
        renderer: CardRendererPort,
    ) -> None:
        self.scraper = scraper
        self.renderer = renderer

    async def execute(
        self,
        profile: TenantProfile,
        output_dir: Path = Path("output/daily"),
    ) -> list[Path]:
        """Return rendered PNG paths if active outages exist, otherwise an empty list."""
        district = profile.region.primary_district
        payload = await self.scraper.fetch_outage_card(district=district)
        if payload is None:
            logger.info(
                "ingestion.no_active_outages",
                profile_id=profile.profile_id,
                district=district,
            )
            return []

        date_slug = datetime.now(ISTANBUL_TZ).strftime("%Y%m%d")
        prefix = f"{profile.profile_id}_outage_{payload.utility_kind.lower()}_{date_slug}"
        return await self.renderer.render_card(
            payload=payload,
            output_dir=output_dir,
            filename_prefix=prefix,
        )
