"""Ingestion scrapers for official utilities, RSS feeds, and municipal portals."""

from newsroom.infrastructure.scrapers.html_listing_scraper import HtmlListingScraper
from newsroom.infrastructure.scrapers.http_client import (
    ResilientHttpClient,
    decode_turkish_html,
    normalize_gaziantep_phone,
    tr_upper,
)
from newsroom.infrastructure.scrapers.morning_brief_scraper import (
    GaziantepMorningBriefScraper,
)
from newsroom.infrastructure.scrapers.municipality_scraper import (
    SahinbeyMunicipalityScraper,
)
from newsroom.infrastructure.scrapers.outage_scraper import (
    GaskiWaterOutageScraper,
    PowerOutageBulletinParser,
)
from newsroom.infrastructure.scrapers.pharmacy_scraper import GaziantepPharmacyScraper
from newsroom.infrastructure.scrapers.rss_scraper import (
    MultiSourceIngestionOrchestrator,
    RssFeedScraper,
    extract_date_from_url,
    extract_opengraph_and_body,
    extract_published_at_from_html,
    resolve_google_news_article,
)

__all__ = [
    "GaskiWaterOutageScraper",
    "GaziantepMorningBriefScraper",
    "GaziantepPharmacyScraper",
    "HtmlListingScraper",
    "MultiSourceIngestionOrchestrator",
    "PowerOutageBulletinParser",
    "ResilientHttpClient",
    "RssFeedScraper",
    "SahinbeyMunicipalityScraper",
    "decode_turkish_html",
    "extract_date_from_url",
    "extract_opengraph_and_body",
    "extract_published_at_from_html",
    "normalize_gaziantep_phone",
    "resolve_google_news_article",
    "tr_upper",
]
