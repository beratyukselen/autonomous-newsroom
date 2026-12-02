"""Async RSS 2.0 / Atom XML scraper, OpenGraph image extractor, and fault-tolerant fan-out."""

import asyncio
import hashlib
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from urllib.parse import urljoin
from zoneinfo import ZoneInfo

import structlog
from bs4 import BeautifulSoup

from newsroom.domain.interfaces.scrapers import ArticleFeedScraperPort, ScrapedArticleData
from newsroom.domain.rules import is_placeholder_or_logo_media
from newsroom.infrastructure.scrapers.http_client import ResilientHttpClient

logger = structlog.get_logger(__name__)

ISTANBUL_TZ = ZoneInfo("Europe/Istanbul")

CONTENT_NS = "{http://purl.org/rss/1.0/modules/content/}encoded"
MEDIA_CONTENT_NS = "{http://search.yahoo.com/mrss/}content"
MEDIA_THUMB_NS = "{http://search.yahoo.com/mrss/}thumbnail"

_TR_MONTHS: dict[str, int] = {
    "ocak": 1,
    "şubat": 2,
    "subat": 2,
    "mart": 3,
    "nisan": 4,
    "mayıs": 5,
    "mayis": 5,
    "haziran": 6,
    "temmuz": 7,
    "ağustos": 8,
    "agustos": 8,
    "eylül": 9,
    "eylul": 9,
    "ekim": 10,
    "kasım": 11,
    "kasim": 11,
    "aralık": 12,
    "aralik": 12,
}

_URL_DATE_PATH_RE = re.compile(r"/(20\d{2})/(0[1-9]|1[0-2])/(0[1-9]|[12]\d|3[01])/")
_LD_DATE_PUBLISHED_RE = re.compile(
    r'"(?:datePublished|dateCreated)"\s*:\s*"([^"]+)"',
    re.IGNORECASE,
)
_TR_LABELED_DATE_RE = re.compile(
    r"(?:Giriş|Yayınlanma|Yayın|Tarih)\s*:?\s*"
    r"(\d{1,2})[./](\d{1,2})[./](20\d{2})(?:\s*[-–—,\s]\s*(\d{1,2}):(\d{2}))?",
    re.IGNORECASE,
)
_TR_MONTH_DATE_RE = re.compile(
    r"\b(\d{1,2})\s+"
    r"(Ocak|Şubat|Subat|Mart|Nisan|Mayıs|Mayis|Haziran|Temmuz|"
    r"Ağustos|Agustos|Eylül|Eylul|Ekim|Kasım|Kasim|Aralık|Aralik)"
    r",?\s+(20\d{2})(?:\s*[-–—,\s]\s*(\d{1,2}):(\d{2}))?\b",
    re.IGNORECASE,
)
_TR_DOTTED_DATE_RE = re.compile(
    r"\b(\d{1,2})\.(\d{1,2})\.(20\d{2})(?:\s*[-–—]\s*(\d{1,2}):(\d{2}))?\b"
)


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


def _parse_pub_date_strict(raw_date: str | None) -> datetime | None:
    """Parse RFC-2822 or ISO-8601 timestamps into timezone-aware UTC datetime, else None."""
    if not raw_date:
        return None
    cleaned = raw_date.strip()
    if not cleaned:
        return None
    try:
        parsed = parsedate_to_datetime(cleaned)
        return parsed.astimezone(UTC) if parsed.tzinfo else parsed.replace(tzinfo=UTC)
    except (TypeError, ValueError):
        pass

    # Normalize compact timezone offsets like +0300 -> +03:00 for Python fromisoformat
    iso_candidate = cleaned.replace("Z", "+00:00")
    iso_candidate = re.sub(r"([+-]\d{2})(\d{2})$", r"\1:\2", iso_candidate)
    try:
        iso = datetime.fromisoformat(iso_candidate)
        if iso.tzinfo is None:
            return iso.replace(tzinfo=ISTANBUL_TZ).astimezone(UTC)
        return iso.astimezone(UTC)
    except ValueError:
        return None


def _parse_pub_date(raw_date: str | None) -> datetime:
    """Parse RFC-2822 or ISO-8601 feed timestamps into timezone-aware UTC datetime."""
    return _parse_pub_date_strict(raw_date) or datetime.now(UTC)


def extract_date_from_url(url: str) -> datetime | None:
    """Extract a `YYYY/MM/DD` publication date embedded in a Turkish news or CDN URL."""
    match = _URL_DATE_PATH_RE.search(url)
    if not match:
        return None
    year, month, day = int(match.group(1)), int(match.group(2)), int(match.group(3))
    try:
        # Assume end-of-day Istanbul (23:59) so same-day URL dates never look artificially stale
        return datetime(year, month, day, 23, 59, tzinfo=ISTANBUL_TZ).astimezone(UTC)
    except ValueError:
        return None


def extract_published_at_from_html(
    html: str,
    *,
    media_urls: Sequence[str] = (),
) -> datetime | None:
    """Extract real article publication timestamp from Turkish news detail HTML.

    Checks OpenGraph/meta tags, JSON-LD `datePublished`, `<time datetime>`, explicit Turkish
    date labels (`Giriş: 14.02.2024`), Turkish month names (`01 Aralık, 2026`), and URL dates.
    """
    soup = BeautifulSoup(html, "html.parser")

    # 1. Standard HTML meta tags (SonDakika, Haberler, DHA, Olay Medya, etc.)
    for selector in (
        'meta[property="article:published_time"]',
        'meta[name="datePublished"]',
        'meta[itemprop="datePublished"]',
        'meta[name="pubdate"]',
        'meta[name="publish-date"]',
        'meta[name="DC.date.issued"]',
        'meta[property="og:published_time"]',
    ):
        tag = soup.select_one(selector)
        if tag is not None:
            parsed = _parse_pub_date_strict(str(tag.get("content", "")))
            if parsed is not None:
                return parsed

    # 2. JSON-LD `"datePublished"` / `"dateCreated"` (Habertürk, DHA, SonDakika, Haberler)
    for match in _LD_DATE_PUBLISHED_RE.finditer(html):
        parsed = _parse_pub_date_strict(match.group(1))
        if parsed is not None:
            return parsed

    # 3. `<time datetime="...">`
    for time_tag in soup.find_all("time", datetime=True):
        parsed = _parse_pub_date_strict(str(time_tag.get("datetime", "")))
        if parsed is not None:
            return parsed

    # 4. Explicit Turkish date cues in top article prose (`Giriş: 14.02.2024 - 11:31`)
    container = soup.select_one("article") or soup.select_one("main") or soup.body or soup
    visible_text = re.sub(r"\s+", " ", container.get_text(" ", strip=True))[:2500]

    labeled = _TR_LABELED_DATE_RE.search(visible_text)
    if labeled:
        day, month, year = int(labeled.group(1)), int(labeled.group(2)), int(labeled.group(3))
        hour = int(labeled.group(4)) if labeled.group(4) else 12
        minute = int(labeled.group(5)) if labeled.group(5) else 0
        try:
            return datetime(year, month, day, hour, minute, tzinfo=ISTANBUL_TZ).astimezone(UTC)
        except ValueError:
            pass

    # 5. Turkish month-name date (`01 Aralık, 2026` — Şahinbey Belediyesi & local portals)
    month_match = _TR_MONTH_DATE_RE.search(visible_text)
    if month_match:
        day = int(month_match.group(1))
        month_num = _TR_MONTHS.get(month_match.group(2).lower())
        year = int(month_match.group(3))
        hour = int(month_match.group(4)) if month_match.group(4) else 23
        minute = int(month_match.group(5)) if month_match.group(5) else 59
        if month_num is not None:
            try:
                return datetime(year, month_num, day, hour, minute, tzinfo=ISTANBUL_TZ).astimezone(
                    UTC
                )
            except ValueError:
                pass

    # 6. Dotted Turkish date (`14.02.2024 - 09:32`) near top of page
    dotted = _TR_DOTTED_DATE_RE.search(visible_text[:1200])
    if dotted:
        day, month, year = int(dotted.group(1)), int(dotted.group(2)), int(dotted.group(3))
        hour = int(dotted.group(4)) if dotted.group(4) else 23
        minute = int(dotted.group(5)) if dotted.group(5) else 59
        try:
            return datetime(year, month, day, hour, minute, tzinfo=ISTANBUL_TZ).astimezone(UTC)
        except ValueError:
            pass

    # 7. Fallback to `/YYYY/MM/DD/` inside article media URLs
    for url in media_urls:
        parsed_url_dt = extract_date_from_url(url)
        if parsed_url_dt is not None:
            return parsed_url_dt

    return None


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
                if resolved not in media_urls and not is_placeholder_or_logo_media(resolved):
                    media_urls.append(resolved)

    container = soup.select_one("article") or soup.select_one("main") or soup.body
    paragraphs: list[str] = []
    if container is not None:
        for p in container.find_all("p"):
            txt = re.sub(r"\s+", " ", p.get_text(" ", strip=True)).strip()
            if len(txt) >= 35:
                paragraphs.append(txt)

    return media_urls, "\n\n".join(paragraphs)


async def resolve_google_news_article(
    url: str,
    *,
    timeout_ms: int = 12000,
) -> tuple[str, str] | None:
    """Follow a Google News JS redirect with headless Chromium to reach the real publisher page.

    Returns `(final_publisher_url, html_content)` when redirection leaves `news.google.com`,
    otherwise returns `None` so callers never accidentally parse Google's own wrapper page.
    """
    if "news.google.com" not in url.lower():
        return None
    try:
        from playwright.async_api import async_playwright

        async with async_playwright() as pw:
            browser = await pw.chromium.launch(headless=True)
            try:
                page = await browser.new_page()
                await page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
                for _ in range(15):
                    if "news.google.com" not in page.url.lower():
                        break
                    await page.wait_for_timeout(300)
                final_url = page.url
                if "news.google.com" in final_url.lower():
                    return None
                # Give publisher meta tags a brief moment to settle after redirect
                await page.wait_for_timeout(500)
                return final_url, await page.content()
            finally:
                await browser.close()
    except Exception as exc:
        logger.warning("scraper.gnews_resolve_failed", url=url[:80], error=str(exc))
        return None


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

            parsed_pub = _parse_pub_date_strict(item.findtext("pubDate"))
            articles.append(
                ScrapedArticleData(
                    source_name=self.source_name,
                    external_id=external_id,
                    url=link,
                    title=title_clean,
                    summary=summary or title_clean,
                    content=final_content or title_clean,
                    media_urls=media_urls,
                    published_at=parsed_pub or datetime.now(UTC),
                    has_verified_published_at=parsed_pub is not None,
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
