"""Configurable HTML news listing scraper for Turkish local district portals."""

import hashlib
import re
from datetime import UTC, datetime
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup

from newsroom.domain.interfaces.scrapers import ScrapedArticleData
from newsroom.infrastructure.scrapers.http_client import ResilientHttpClient
from newsroom.infrastructure.scrapers.rss_scraper import extract_date_from_url

_IGNORED_LINK_HOST_TOKENS: tuple[str, ...] = (
    "youtube.com",
    "youtu.be",
    "twitter.com",
    "x.com",
    "instagram.com",
    "facebook.com",
    "tiktok.com",
    "whatsapp.com",
    "t.me",
)

_IGNORED_HREF_SUBSTRINGS: tuple[str, ...] = (
    "/service/rss",
    "rss.asp",
    "mailto:",
    "tel:",
    "javascript:",
)


def _extract_anchor_thumbnail(anchor: object, base_url: str) -> list[str]:
    """Find best candidate thumbnail image inside an anchor or its immediate card wrapper."""
    from bs4 import Tag

    if not isinstance(anchor, Tag):
        return []

    img_tag = anchor.find("img")
    if img_tag is None and isinstance(anchor.parent, Tag):
        img_tag = anchor.parent.find("img")
    if not isinstance(img_tag, Tag):
        return []

    for attr in ("data-src", "data-original", "data-lazy-src", "src"):
        raw = str(img_tag.get(attr, "")).strip()
        if not raw or raw.startswith("data:") or "blank." in raw.lower():
            continue
        return [urljoin(base_url, raw)]
    return []


class HtmlListingScraper:
    """Generic CSS-scoped HTML news listing scraper implementing `ArticleFeedScraperPort`."""

    def __init__(
        self,
        *,
        source_name: str,
        listing_url: str,
        container_selector: str = "main",
        href_contains: str | None = None,
        max_items: int = 12,
        min_title_chars: int = 24,
        http_client: ResilientHttpClient | None = None,
    ) -> None:
        self.source_name = source_name
        self.listing_url = listing_url
        self.container_selector = container_selector
        self.href_contains = href_contains.lower() if href_contains else None
        self.max_items = max_items
        self.min_title_chars = min_title_chars
        self.http_client = http_client or ResilientHttpClient()

    async def fetch_articles(self) -> list[ScrapedArticleData]:
        """Download listing HTML and extract up to `max_items` normalized articles."""
        html = await self.http_client.get_text(self.listing_url)
        return self.parse_listing_html(html)

    def parse_listing_html(self, html: str) -> list[ScrapedArticleData]:
        """Parse deduplicated headline anchors within configured container selector(s)."""
        soup = BeautifulSoup(html, "html.parser")
        containers = soup.select(self.container_selector) if self.container_selector else []
        if not containers:
            containers = [soup.body or soup]

        seen_urls: set[str] = set()
        results: list[ScrapedArticleData] = []
        listing_normalized = self.listing_url.rstrip("/")

        for container in containers:
            for anchor in container.find_all("a", href=True):
                raw_href = str(anchor.get("href", "")).strip()
                if not raw_href or raw_href.startswith("#"):
                    continue
                lower_href = raw_href.lower()
                if any(tok in lower_href for tok in _IGNORED_HREF_SUBSTRINGS):
                    continue

                full_url = urljoin(self.listing_url, raw_href)
                if full_url.rstrip("/") == listing_normalized or full_url in seen_urls:
                    continue

                host = (urlparse(full_url).hostname or "").lower()
                if any(tok in host for tok in _IGNORED_LINK_HOST_TOKENS):
                    continue

                if self.href_contains and self.href_contains not in full_url.lower():
                    continue

                title_attr = re.sub(r"\s+", " ", str(anchor.get("title", "")).strip())
                text_body = re.sub(r"\s+", " ", anchor.get_text(" ", strip=True)).strip()
                headline = title_attr if len(title_attr) >= self.min_title_chars else text_body
                if len(headline) < self.min_title_chars:
                    continue

                seen_urls.add(full_url)
                media_urls = _extract_anchor_thumbnail(anchor, self.listing_url)
                ext_id = hashlib.sha256(f"{self.source_name}:{full_url}".encode()).hexdigest()[:32]
                rich_summary = text_body if len(text_body) > len(headline) else headline
                detected_dt = extract_date_from_url(full_url)
                if detected_dt is None and media_urls:
                    detected_dt = extract_date_from_url(media_urls[0])
                results.append(
                    ScrapedArticleData(
                        source_name=self.source_name,
                        external_id=ext_id,
                        url=full_url,
                        title=headline,
                        summary=rich_summary,
                        content=rich_summary,
                        media_urls=media_urls,
                        published_at=detected_dt or datetime.now(UTC),
                        has_verified_published_at=detected_dt is not None,
                    )
                )
                if len(results) >= self.max_items:
                    return results

        return results
