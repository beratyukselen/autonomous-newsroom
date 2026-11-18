"""Unit tests for RSS, Şahinbey Municipality, and MultiSourceIngestionOrchestrator."""

from newsroom.domain.interfaces.scrapers import ScrapedArticleData
from newsroom.infrastructure.scrapers import (
    MultiSourceIngestionOrchestrator,
    RssFeedScraper,
    SahinbeyMunicipalityScraper,
    extract_opengraph_and_body,
)

SAMPLE_RSS_XML = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:content="http://purl.org/rss/1.0/modules/content/">
  <channel>
    <title>Gaziantep Yerel Haber</title>
    <item>
      <title><![CDATA[Şahinbey'de zabıtadan denetim atağı]]></title>
      <link>https://www.olaymedya.com/haber/101/sahinbeyde-zabitadan-denetim</link>
      <guid>https://www.olaymedya.com/haber/101/sahinbeyde-zabitadan-denetim</guid>
      <pubDate>Wed, 18 Nov 2026 02:30:00 +0300</pubDate>
      <description><![CDATA[
        <p><img src="https://cdn.olaymedya.com/news/101.jpg" />
        Şahinbey Belediyesi ekipleri sahada.</p>
      ]]></description>
      <content:encoded><![CDATA[
        <p>Şahinbey Belediyesi Zabıta Müdürlüğü ekipleri Karataş Mahallesi'nde
        zincir marketleri denetledi.</p>
      ]]></content:encoded>
    </item>
  </channel>
</rss>
"""

SAMPLE_MUNICIPALITY_HTML = """
<html>
  <body>
    <a href="/haber/1/11051/sahinbey-zabitasindan-gecit-yok.aspx">
      <img src="/uploads/zabita.jpg" />
      Şahinbey Zabıtasından Son Kullanma Tarihi Geçmiş Ürünlere Geçit Yok
    </a>
    <a href="/haber/1/11061/belediyemizden-vatandasa-zeytinyagi.aspx">
      Belediyemizden Vatandaşa Uygun ve Kaliteli Zeytinyağı
    </a>
    <a href="/haber/1/11061/belediyemizden-vatandasa-zeytinyagi.aspx">
      Belediyemizden Vatandaşa Uygun ve Kaliteli Zeytinyağı Detaylı Uzun Metin...
    </a>
  </body>
</html>
"""


def test_rss_scraper_extracts_cdata_content_and_embedded_image() -> None:
    scraper = RssFeedScraper(source_name="Olay Medya", feed_url="https://example.com/rss")
    articles = scraper.parse_xml(SAMPLE_RSS_XML)

    assert len(articles) == 1
    art = articles[0]
    assert art.title == "Şahinbey'de zabıtadan denetim atağı"
    assert art.summary == "Şahinbey Belediyesi ekipleri sahada."
    assert "Karataş Mahallesi'nde zincir marketleri denetledi" in art.content
    assert art.media_urls == ["https://cdn.olaymedya.com/news/101.jpg"]
    assert art.published_at.year == 2026


def test_sahinbey_municipality_deduplicates_and_orders_newest_first() -> None:
    scraper = SahinbeyMunicipalityScraper()
    items = scraper.parse_listing_html(SAMPLE_MUNICIPALITY_HTML)

    assert len(items) == 2
    # ID 11061 comes before 11051!
    assert "11061" in items[0].url
    assert items[0].title == "Belediyemizden Vatandaşa Uygun ve Kaliteli Zeytinyağı"
    assert "11051" in items[1].url
    assert items[1].media_urls == ["https://www.sahinbey.bel.tr/uploads/zabita.jpg"]


def test_extract_opengraph_and_body_paragraphs() -> None:
    html = """
    <html>
      <head><meta property="og:image" content="/img/hero.jpg" /></head>
      <body>
        <article>
          <p>Kısa.</p>
          <p>Gaziantep Şahinbey ilçesinde yeni kavşak düzenleme çalışmaları hızla devam ediyor.</p>
        </article>
      </body>
    </html>
    """
    imgs, body = extract_opengraph_and_body(html, base_url="https://www.gaziantep27.net")
    assert imgs == ["https://www.gaziantep27.net/img/hero.jpg"]
    assert "kavşak düzenleme çalışmaları" in body


class _HealthyStubScraper:
    async def fetch_articles(self) -> list[ScrapedArticleData]:
        return [
            ScrapedArticleData(
                source_name="Healthy",
                external_id="id-1",
                url="https://example.com/a1",
                title="Başlık",
                summary="Özet",
                content="İçerik",
            )
        ]


class _BrokenStubScraper:
    async def fetch_articles(self) -> list[ScrapedArticleData]:
        msg = "Connection timed out"
        raise RuntimeError(msg)


async def test_orchestrator_isolates_failing_scraper() -> None:
    orchestrator = MultiSourceIngestionOrchestrator(
        scrapers=[_BrokenStubScraper(), _HealthyStubScraper()]
    )
    collected = await orchestrator.collect_all()
    assert len(collected) == 1
    assert collected[0].url == "https://example.com/a1"
