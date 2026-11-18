"""Async RSS 2.0 / Atom XML scraper, OpenGraph image extractor, and fault-tolerant fan-out."""

import asyncio
import hashlib
import re
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from urllib.parse import urljoin

import structlog
from bs4 import BeautifulSoup

from newsroom.domain.interfaces.scrapers import ArticleFeedScraperPort, ScrapedArticleData
from newsroom.infrastructure.scrapers.http_client import ResilientHttpClient

logger = structlog.get_logger(__name__)

CONTENT_NS = "{http://purl.org/rss/1.0/modules/content/}encoded"
MEDIA_CONTENT_NS = "{http://search.yahoo.com/mrss/}content"
MEDIA_THUMB_NS = "{http://search.yahoo.com/mrss/}thumbnail"


def _strip_html_and_collect_images(raw_html: str, base_url: str = "") -> tuple[str, list[str]]:
    """Strip HTML tags into clean prose and extract embedded `<img>` URLs."""
    if not raw_html:
        return "", []
    soup = BeautifulSoup(raw_html, "html.parser")
    images: list[str] = []
    for img in soup.select("img[src]"):
        src = str(img.get("src", "")).strip()
        if src and not src.startswith("data:"):
            resolved = urljoin(base_url, src) if base_url else src
            if resolved not in images:
                images.append(resolved)
    text = re.sub(r"\s+", " ", soup.get_text(" ", strip=True)).strip()
    return text, images


def _parse_pub_date(raw_date: str | None) -> datetime:
    """Parse RFC-2822 or ISO-8601 feed timestamps into timezone-aware UTC datetime."""
    if not raw_date:
        return datetime.now(UTC)
    cleaned = raw_date.strip()
    try:
        parsed = parsedate_to_datetime(cleaned)
        return parsed.astimezone(UTC) if parsed.tzinfo else parsed.replace(tzinfo=UTC)
    except (TypeError, ValueError):
        pass

    try:
        iso = datetime.fromisoformat(cleaned.replace("Z", "+00:00"))
        return iso.astimezone(UTC) if iso.tzinfo else iso.replace(tzinfo=UTC)
    except ValueError:
        return datetime.now(UTC)


def extract_opengraph_and_body(html: str, base_url: str = "") -> tuple[list[str], str]:
    """Extract `og:image`/`twitter:image` media URLs and main article paragraphs from HTML."""
    soup = BeautifulSoup(html, "html.parser")
    media_urls: list[str] = []

    for selector in (
        'meta[property="og:image"]',
        'meta[name="twitter:image"]',
        'link[rel="image_src"]',
    ):
        tag = soup.select_one(selector)
        if tag is not None:
            raw_url = str(tag.get("content") or tag.get("href") or "").strip()
            if raw_url:
                resolved = urljoin(base_url, raw_url) if base_url else raw_url
                if resolved not in media_urls:
                    media_urls.append(resolved)

    container = soup.select_one("article") or soup.select_one("main") or soup.body
    paragraphs: list[str] = []
    if container is not None:
        for p in container.find_all("p"):
            txt = re.sub(r"\s+", " ", p.get_text(" ", strip=True)).strip()
            if len(txt) >= 35:
                paragraphs.append(txt)

    return media_urls, "\n\n".join(paragraphs)


class RssFeedScraper:
    """Scrapes standard RSS 2.0 XML feeds (local Gaziantep newspapers & Google News RSS)."""

    def __init__(
        self,
        source_name: str,
        feed_url: str,
        max_items: int = 20,
        http_client: ResilientHttpClient | None = None,
    ) -> None:
        self.source_name = source_name
        self.feed_url = feed_url
        self.max_items = max_items
        self.http_client = http_client or ResilientHttpClient()

    async def fetch_articles(self) -> list[ScrapedArticleData]:
        """Fetch RSS XML and parse up to `max_items` normalized articles."""
        xml_text = await self.http_client.get_text(self.feed_url)
        return self.parse_xml(xml_text)

    def parse_xml(self, xml_text: str) -> list[ScrapedArticleData]:
        """Parse RSS `<item>` nodes including CDATA `<content:encoded>` and media tags."""
        cleaned_xml = xml_text.lstrip("\ufeff \t\r\n")
        root = ET.fromstring(cleaned_xml)
        articles: list[ScrapedArticleData] = []

        for item in root.findall(".//item")[: self.max_items]:
            raw_title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            if not raw_title or not link:
                continue

            guid = (item.findtext("guid") or link).strip()
            external_id = hashlib.sha256(f"{self.source_name}:{guid}".encode()).hexdigest()[:32]

            raw_desc = item.findtext("description") or ""
            raw_encoded = item.findtext(CONTENT_NS) or ""

            summary, desc_imgs = _strip_html_and_collect_images(raw_desc, base_url=link)
            body_text, body_imgs = _strip_html_and_collect_images(raw_encoded, base_url=link)

            media_urls: list[str] = []
            for tag_name in ("enclosure", MEDIA_CONTENT_NS, MEDIA_THUMB_NS):
                for media_el in item.findall(tag_name):
                    m_url = (media_el.attrib.get("url") or "").strip()
                    if m_url and m_url not in media_urls:
                        media_urls.append(urljoin(link, m_url))

            direct_img = (item.findtext("image") or "").strip()
            if direct_img and direct_img.startswith("http") and direct_img not in media_urls:
                media_urls.append(direct_img)

            for img_url in [*desc_imgs, *body_imgs]:
                if img_url not in media_urls:
                    media_urls.append(img_url)

            title_clean = re.sub(r"\s+", " ", raw_title)
            final_content = body_text if len(body_text) > len(summary) else summary

            articles.append(
                ScrapedArticleData(
                    source_name=self.source_name,
                    external_id=external_id,
                    url=link,
                    title=title_clean,
                    summary=summary or title_clean,
                    content=final_content or title_clean,
                    media_urls=media_urls,
                    published_at=_parse_pub_date(item.findtext("pubDate")),
                )
            )

        return articles


class MultiSourceIngestionOrchestrator:
    """Runs multiple `ArticleFeedScraperPort` adapters concurrently with fault isolation."""

    def __init__(self, scrapers: list[ArticleFeedScraperPort]) -> None:
        self.scrapers = scrapers

    async def collect_all(self) -> list[ScrapedArticleData]:
        """Gather articles across all scrapers without letting one failed source abort others."""
        results = await asyncio.gather(
            *(scraper.fetch_articles() for scraper in self.scrapers),
            return_exceptions=True,
        )
        merged: list[ScrapedArticleData] = []
        seen_urls: set[str] = set()

        for res in results:
            if isinstance(res, BaseException):
                logger.warning("ingestion.source_failed", error=str(res))
                continue
            for article in res:
                if article.url not in seen_urls:
                    seen_urls.add(article.url)
                    merged.append(article)

        return merged
