"""Ingestion scrapers for official utilities, RSS feeds, and municipal portals."""

from newsroom.infrastructure.scrapers.http_client import (
    ResilientHttpClient,
    decode_turkish_html,
    normalize_gaziantep_phone,
    tr_upper,
)
from newsroom.infrastructure.scrapers.outage_scraper import (
    GaskiWaterOutageScraper,
    PowerOutageBulletinParser,
)
from newsroom.infrastructure.scrapers.pharmacy_scraper import GaziantepPharmacyScraper

__all__ = [
    "GaskiWaterOutageScraper",
    "GaziantepPharmacyScraper",
    "PowerOutageBulletinParser",
    "ResilientHttpClient",
    "decode_turkish_html",
    "normalize_gaziantep_phone",
    "tr_upper",
]
