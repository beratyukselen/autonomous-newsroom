"""Async RSS 2.0 / Atom XML scraper, OpenGraph image extractor, and fault-tolerant fan-out."""

import asyncio
import hashlib
import html as html_lib
import json
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import urljoin
from zoneinfo import ZoneInfo

import structlog
from bs4 import BeautifulSoup, Tag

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

_ARTICLE_LD_TYPES: frozenset[str] = frozenset(
    {
        "newsarticle",
        "article",
        "reportagenewsarticle",
        "blogposting",
        "liveblogposting",
    }
)

_BOILERPLATE_PHRASES: tuple[str, ...] = (
    "izin alınmadan",
    "iktibas edilemez",
    "izinsiz olarak kopyalanamaz",
    "tüm hakları saklıdır",
    "çerez politikası",
    "çerezleri kullanıyoruz",
    "kvkk",
    "aydınlatma metni",
    "bizi takip edin",
    "google news'te takip",
    "google haberler'de takip",
    "whatsapp ihbar hattı",
    "son dakika haberler, köşe yazıları",
    "abone ol",
)

_BOT_CHALLENGE_MARKERS: tuple[str, ...] = (
    "just a moment...",
    "attention required! | cloudflare",
    "cf-browser-verification",
    "checking your browser before accessing",
    "enable javascript and cookies to continue",
    "access denied",
    "403 forbidden",
)


def _iter_jsonld_nodes(payload: Any) -> list[dict[str, Any]]:
    """Flatten nested JSON-LD dicts, lists, and `@graph` arrays into a list of node dicts."""
    nodes: list[dict[str, Any]] = []
    if isinstance(payload, dict):
        nodes.append(payload)
        graph = payload.get("@graph")
        if isinstance(graph, list):
            for child in graph:
                nodes.extend(_iter_jsonld_nodes(child))
    elif isinstance(payload, list):
        for item in payload:
            nodes.extend(_iter_jsonld_nodes(item))
    return nodes


def _node_type_set(node: dict[str, Any]) -> set[str]:
    raw_type = node.get("@type")
    if isinstance(raw_type, str):
        return {raw_type.lower()}
    if isinstance(raw_type, list):
        return {str(t).lower() for t in raw_type}
    return set()


def _extract_jsonld_metadata(soup: BeautifulSoup) -> tuple[datetime | None, str]:
    """Extract `(datePublished, articleBody)` from structured JSON-LD scripts if present."""
    article_dt: datetime | None = None
    fallback_dt: datetime | None = None
    best_body = ""

    for script in soup.find_all("script", type=re.compile(r"ld\+json", re.IGNORECASE)):
        raw_text = (script.string or script.get_text() or "").strip()
        if not raw_text:
            continue
        try:
            parsed = json.loads(raw_text)
        except json.JSONDecodeError:
            continue

        for node in _iter_jsonld_nodes(parsed):
            types = _node_type_set(node)
            is_article = bool(types & _ARTICLE_LD_TYPES)

            for date_key in ("datePublished", "dateCreated"):
                raw_dt = node.get(date_key)
                if isinstance(raw_dt, str):
                    dt = _parse_pub_date_strict(raw_dt)
                    if dt is not None:
                        if is_article and article_dt is None:
                            article_dt = dt
                        elif fallback_dt is None:
                            fallback_dt = dt
                        break

            raw_body = node.get("articleBody")
            if isinstance(raw_body, str):
                unescaped = html_lib.unescape(raw_body)
                if "<" in unescaped and ">" in unescaped:
                    unescaped = BeautifulSoup(unescaped, "html.parser").get_text(" ", strip=True)
                cleaned_body = re.sub(r"\s+", " ", unescaped).strip()
                if len(cleaned_body) > len(best_body):
                    best_body = cleaned_body

    return article_dt or fallback_dt, best_body


def _is_boilerplate_paragraph(text: str) -> bool:
    """Return True for Turkish legal/cookie/subscription footer noise paragraphs."""
    lowered = text.replace("İ", "i").replace("I", "ı").lower()
    return any(phrase in lowered for phrase in _BOILERPLATE_PHRASES)


def _is_bot_challenge_html(html: str) -> bool:
    """Return True if HTML looks like a Cloudflare/WAF block or empty stub page."""
    if not html or len(html) < 250:
        return True
    sample = html[:6000].lower()
    if any(marker in sample for marker in _BOT_CHALLENGE_MARKERS):
        return True
    return "<title>403" in sample or "<title>404" in sample


def _collect_clean_paragraphs(container: Tag) -> list[str]:
    """Extract deduplicated clean prose paragraphs from a DOM container."""
    paragraphs: list[str] = []
    seen: set[str] = set()
    for p in container.find_all("p"):
        txt = re.sub(r"\s+", " ", p.get_text(" ", strip=True)).strip()
        if len(txt) < 35 or _is_boilerplate_paragraph(txt):
            continue
        if txt not in seen:
            seen.add(txt)
            paragraphs.append(txt)
    return paragraphs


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

    # 2. Structured JSON-LD `datePublished` / `dateCreated` (prioritizing NewsArticle nodes)
    ld_dt, _ = _extract_jsonld_metadata(soup)
    if ld_dt is not None:
        return ld_dt

    # 2b. Regex fallback for malformed JSON-LD blocks (Habertürk, DHA, SonDakika, etc.)
    for match in _LD_DATE_PUBLISHED_RE.finditer(html):
        parsed = _parse_pub_date_strict(match.group(1))
        if parsed is not None:
            return parsed

    # 3. `<time datetime="...">` (prefer article/main scope before whole page)
    primary_scope = soup.select_one("article") or soup.select_one("main")
    if primary_scope is not None:
        for time_tag in primary_scope.find_all("time", datetime=True):
            parsed = _parse_pub_date_strict(str(time_tag.get("datetime", "")))
            if parsed is not None:
                return parsed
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
    """Extract `og:image`/`twitter:image` media URLs and clean full article prose from HTML.

    Cascades from `<article>` -> `<main>` -> `<body>` (plus JSON-LD `articleBody` fallback)
    so sites with tiny sidebar `<article>` stubs never starve the editorial AI of body text,
    while stripping navigation, footers, scripts, and Turkish copyright/cookie boilerplate.
    """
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

    _, ld_body = _extract_jsonld_metadata(soup)

    # Remove non-article structural chrome before harvesting `<p>` elements
    for noise_tag in soup.find_all(
        ["script", "style", "nav", "footer", "aside", "form", "noscript"]
    ):
        noise_tag.decompose()

    best_p_body = ""
    candidate_containers: list[Tag] = []
    articles = soup.find_all("article")
    if articles:
        # Pick the article container with the most visible text (skip tiny sidebar cards)
        largest_article = max(articles, key=lambda el: len(el.get_text(" ", strip=True)))
        candidate_containers.append(largest_article)
    main_el = soup.select_one("main")
    if main_el is not None:
        candidate_containers.append(main_el)
    if soup.body is not None:
        candidate_containers.append(soup.body)

    for container in candidate_containers:
        paragraphs = _collect_clean_paragraphs(container)
        joined = "\n\n".join(paragraphs)
        if len(joined) > len(best_p_body):
            best_p_body = joined
        if len(best_p_body) >= 220:
            break

    if ld_body and (len(best_p_body) < 180 or len(ld_body) > len(best_p_body) + 200):
        final_body = ld_body
    else:
        final_body = best_p_body

    return media_urls, final_body


async def resolve_google_news_article(
    url: str,
    *,
    timeout_ms: int = 12000,
) -> tuple[str, str] | None:
    """Follow a Google News JS redirect with headless Chromium to reach the real publisher page.

    Returns `(final_publisher_url, html_content)` when redirection leaves `news.google.com` and
    loads a valid non-challenge publisher document; otherwise returns `None`.
    """
    if "news.google.com" not in url.lower():
        return None
    try:
        from playwright.async_api import async_playwright

        async with async_playwright() as pw:
            browser = await pw.chromium.launch(headless=True)
            try:
                page = await browser.new_page(
                    user_agent=(
                        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                        "AppleWebKit/537.36 (KHTML, like Gecko) "
                        "Chrome/131.0.0.0 Safari/537.36"
                    )
                )
                response = await page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
                for _ in range(15):
                    if "news.google.com" not in page.url.lower():
                        break
                    await page.wait_for_timeout(300)
                final_url = page.url
                if "news.google.com" in final_url.lower():
                    return None
                # Give publisher meta tags a brief moment to settle after redirect
                await page.wait_for_timeout(600)
                if response is not None and response.status >= 400 and response.url == final_url:
                    logger.warning(
                        "scraper.gnews_publisher_http_error",
                        url=final_url[:90],
                        status=response.status,
                    )
                    return None
                content = await page.content()
                if _is_bot_challenge_html(content):
                    logger.warning("scraper.gnews_publisher_blocked", url=final_url[:90])
                    return None
                return final_url, content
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
