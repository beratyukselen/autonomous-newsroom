"""Şahinbey Municipality (sahinbey.bel.tr) official news & announcement scraper."""

import hashlib
import re
from urllib.parse import urljoin

from bs4 import BeautifulSoup

from newsroom.domain.interfaces.scrapers import ScrapedArticleData
from newsroom.infrastructure.scrapers.http_client import ResilientHttpClient
from newsroom.infrastructure.scrapers.rss_scraper import extract_opengraph_and_body

HABER_PATH_RE = re.compile(r"^/haber/\d+/(\d+)/[^\"'#?]+\.aspx$", re.IGNORECASE)


class SahinbeyMunicipalityScraper:
    """Scrapes official municipal news from sahinbey.bel.tr (`iso-8859-9` encoded)."""

    DEFAULT_URL = "https://www.sahinbey.bel.tr/Default"
    BASE_ORIGIN = "https://www.sahinbey.bel.tr"

    def __init__(
        self,
        listing_url: str = DEFAULT_URL,
        source_name: str = "Şahinbey Belediyesi Resmi Duyurular",
        max_items: int = 10,
        enrich_details: bool = False,
        http_client: ResilientHttpClient | None = None,
    ) -> None:
        self.listing_url = listing_url
        self.source_name = source_name
        self.max_items = max_items
        self.enrich_details = enrich_details
        self.http_client = http_client or ResilientHttpClient()

    async def fetch_articles(self) -> list[ScrapedArticleData]:
        """Fetch municipal homepage, extract latest `/haber/` items, and optionally enrich."""
        html = await self.http_client.get_text(self.listing_url, force_encoding="iso-8859-9")
        items = self.parse_listing_html(html)

        if self.enrich_details:
            for item in items:
                try:
                    detail_html = await self.http_client.get_text(
                        item.url, force_encoding="iso-8859-9"
                    )
                    imgs, body = extract_opengraph_and_body(detail_html, base_url=self.BASE_ORIGIN)
                    for img in imgs:
                        if img not in item.media_urls:
                            item.media_urls.append(img)
                    if body:
                        item.content = body
                except RuntimeError:
                    continue

        return items

    def parse_listing_html(self, html: str) -> list[ScrapedArticleData]:
        """Extract deduplicated municipal news items ordered newest-first by numeric ID."""
        soup = BeautifulSoup(html, "html.parser")
        by_id: dict[int, tuple[str, str, list[str]]] = {}

        for anchor in soup.find_all("a", href=True):
            href = str(anchor.get("href", "")).strip()
            match = HABER_PATH_RE.match(href)
            if not match:
                continue

            news_id = int(match.group(1))
            raw_title = re.sub(r"\s+", " ", anchor.get_text(" ", strip=True)).strip()
            raw_title = raw_title.replace("´", "'")
            if len(raw_title) < 12:
                continue

            full_url = urljoin(self.BASE_ORIGIN, href)
            thumb_urls: list[str] = []
            img_tag = anchor.find("img", src=True)
            if img_tag is not None:
                img_src = str(img_tag.get("src", "")).strip()
                if img_src and not img_src.startswith("data:"):
                    thumb_urls.append(urljoin(self.BASE_ORIGIN, img_src))

            existing = by_id.get(news_id)
            if existing is None or (len(thumb_urls) > len(existing[2])):
                # Prefer clean concise headline if duplicate anchor exists
                chosen_title = (
                    existing[1]
                    if existing is not None and 12 <= len(existing[1]) < len(raw_title)
                    else raw_title
                )
                merged_thumbs = list({*(existing[2] if existing else []), *thumb_urls})
                by_id[news_id] = (full_url, chosen_title, merged_thumbs)

        sorted_ids = sorted(by_id.keys(), reverse=True)[: self.max_items]
        results: list[ScrapedArticleData] = []
        for nid in sorted_ids:
            url, title, media = by_id[nid]
            ext_id = hashlib.sha256(f"sahinbey-bel:{nid}".encode()).hexdigest()[:32]
            results.append(
                ScrapedArticleData(
                    source_name=self.source_name,
                    external_id=ext_id,
                    url=url,
                    title=title,
                    summary=title,
                    content=title,
                    media_urls=media,
                )
            )
        return results
