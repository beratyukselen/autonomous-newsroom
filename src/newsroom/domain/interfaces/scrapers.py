"""Hexagonal port interfaces for news and official utility scrapers."""

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Protocol

from newsroom.application.dto.visual_cards import (
    PharmacyDutyPayload,
    UtilityOutagePayload,
)


def _utc_now() -> datetime:
    return datetime.now(UTC)


@dataclass(slots=True)
class ScrapedArticleData:
    """Normalized raw article record produced by RSS or HTML scrapers."""

    source_name: str
    external_id: str
    url: str
    title: str
    summary: str
    content: str
    media_urls: list[str] = field(default_factory=list)
    published_at: datetime = field(default_factory=_utc_now)
    has_verified_published_at: bool = False


class PharmacyDutyScraperPort(Protocol):
    """Port for scraping daily on-duty pharmacies into a visual card payload."""

    async def fetch_duty_card(self, district: str = "ŞAHİNBEY") -> PharmacyDutyPayload:
        """Fetch active on-duty pharmacies for the target district."""
        ...


class UtilityOutageScraperPort(Protocol):
    """Port for scraping planned or emergency power/water outages."""

    async def fetch_outage_card(self, district: str = "ŞAHİNBEY") -> UtilityOutagePayload | None:
        """Fetch active outages for the target district, or None if none exist."""
        ...


class ArticleFeedScraperPort(Protocol):
    """Port for scraping news articles or municipal announcements."""

    async def fetch_articles(self) -> list[ScrapedArticleData]:
        """Fetch latest articles from the configured feed or portal."""
        ...
