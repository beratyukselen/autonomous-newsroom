"""Unit tests for copyright safeguards, HTML listing scrapers, and National Critical radar."""

from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from newsroom.application.dto.agent_outputs import ArtDirectionPackage, EditorialClassification
from newsroom.application.dto.visual_cards import BaseCardPayload
from newsroom.application.use_cases import (
    EditorialPublishingUseCase,
    ProducePostFromClusterUseCase,
    build_article_scrapers_for_profile,
)
from newsroom.core.config import Settings
from newsroom.domain.entities import EventClusterEntity, RawArticleEntity
from newsroom.domain.enums import EventCategory, TemplateType, VisualTheme
from newsroom.domain.rules import (
    append_source_attribution,
    extract_source_labels,
    is_agency_protected_media,
    is_article_fresh,
    is_placeholder_or_logo_media,
)
from newsroom.infrastructure.ai import (
    DeterministicMockLLMClient,
    GeoRelevanceFilter,
    LangfuseHttpTracer,
    NewsroomMultiAgentGraph,
)
from newsroom.infrastructure.db.post_repository import InMemoryPostRepository
from newsroom.infrastructure.publishers import DryRunInstagramPublisher, DryRunTelegramNotifier
from newsroom.infrastructure.scrapers import (
    HtmlListingScraper,
    extract_date_from_url,
    extract_opengraph_and_body,
    extract_published_at_from_html,
)
from newsroom.infrastructure.vision import LocalAtmosphericBackgroundGenerator


def test_agency_photo_filter_blocks_aa_iha_dha_and_allows_official_sources() -> None:
    # Agency CDN domains and URL tokens MUST be blocked
    assert is_agency_protected_media("https://image.dha.com.tr/i/dha/75/0x408/abc.jpg") is True
    assert is_agency_protected_media("https://cdnuploads.aa.com.tr/uploads/2026/photo.jpg") is True
    assert is_agency_protected_media("https://i.iha.com.tr/Contents/images/2026/1.jpg") is True
    assert is_agency_protected_media("https://cdn.site.com/uploads/gaziantep-iha-123.jpg") is True

    # Habertürk or local mirror republishing AA/DHA text credit MUST drop the photo
    assert (
        is_agency_protected_media(
            "https://im.haberturk.com/yerel_haber/2026/11/photo.jpg",
            source_name="Habertürk Yerel Şahinbey",
            article_text="Gaziantep - DHA Restoranda yangın çıktı",
        )
        is True
    )
    assert (
        is_agency_protected_media(
            "https://www.gaziantep27.net/images/news.jpg",
            source_name="Gaziantep 27 Gazetesi",
            article_text="Şahinbey'de yapılan açılış töreni (AA) yoğun ilgi gördü.",
        )
        is True
    )

    # Official municipal/government domains MUST ALWAYS be allowed
    assert (
        is_agency_protected_media(
            "https://www.sahinbey.bel.tr/upload/haber/12345.jpg",
            source_name="Şahinbey Belediyesi Resmi Duyurular",
            article_text="Şahinbey Belediyesi projesi (AA) haberinde de yer aldı.",
        )
        is False
    )

    # Clean non-agency local newspaper photo is allowed
    assert (
        is_agency_protected_media(
            "https://www.gaziantep27.net/images/karatas-park.jpg",
            source_name="Gaziantep 27 Gazetesi",
            article_text="Karataş Mahallesi'nde yeni park vatandaşların hizmetine açıldı.",
        )
        is False
    )


def test_source_attribution_extracts_clean_labels_and_inserts_above_hashtags() -> None:
    labels = extract_source_labels(
        [
            (
                "DHA Şahinbey",
                "https://www.dha.com.tr/yerel-haberler/gaziantep/sahinbey/1",
                "Başlık",
            ),
            (
                "Şahinbey Belediyesi Resmi Duyurular",
                "https://www.sahinbey.bel.tr/haber/1/2/x.aspx",
                "Duyuru",
            ),
            (
                "Google News RSS — Şahinbey Odaklı",
                "https://news.google.com/rss/articles/xyz",
                "Karataş'ta yeni düzenleme - Gaziantep Postası",
            ),
            (
                "DHA Şahinbey",
                "https://www.dha.com.tr/yerel-haberler/gaziantep/sahinbey/2",
                "Tekrar",
            ),
        ]
    )
    assert labels == ["DHA", "Şahinbey Belediyesi", "Gaziantep Postası"]

    caption_with_tags = "Karataş'ta yeni spor tesisi açıldı.\n\n#şahinbey #gaziantep"
    credited = append_source_attribution(caption_with_tags, labels[:2])
    assert credited == (
        "Karataş'ta yeni spor tesisi açıldı.\n\n"
        "📰 Kaynak: DHA, Şahinbey Belediyesi\n\n"
        "#şahinbey #gaziantep"
    )
    # Idempotent: calling twice never duplicates
    assert append_source_attribution(credited, labels[:2]) == credited


def test_html_listing_scraper_filters_container_and_href_guard() -> None:
    sample_html = """
    <html><body>
      <aside>
        <a href="/konya/konyada-trafik-kazasi-123"
           title="Konya'da zincirleme trafik kazası yaşandı">
          Konya'da zincirleme trafik kazası yaşandı
        </a>
      </aside>
      <article>
        <a href="/yerel-haberler/gaziantep/sahinbey/restoranda-yangin-999"
           title="Şahinbey Karataş'ta restoranda çıkan yangın söndürüldü">
          <img data-src="https://image.dha.com.tr/i/dha/75/0x408/abc.jpg" />
        </a>
        <a href="https://youtube.com/channel/123" title="Youtube kanalımıza abone olmayı unutmayın">
          Youtube kanalımıza abone olmayı unutmayın
        </a>
      </article>
    </body></html>
    """
    scraper = HtmlListingScraper(
        source_name="DHA Şahinbey",
        listing_url="https://www.dha.com.tr/gaziantep/sahinbey-haberleri/",
        container_selector="article",
        href_contains="/sahinbey/",
        max_items=5,
    )
    items = scraper.parse_listing_html(sample_html)
    assert len(items) == 1
    assert (
        items[0].url
        == "https://www.dha.com.tr/yerel-haberler/gaziantep/sahinbey/restoranda-yangin-999"
    )
    assert "Karataş" in items[0].title
    assert items[0].media_urls == ["https://image.dha.com.tr/i/dha/75/0x408/abc.jpg"]


def test_profile_loads_all_new_sahinbey_and_national_sources() -> None:
    profile = Settings(active_profile="sahinbey").load_tenant_profile()
    scrapers = build_article_scrapers_for_profile(profile, max_items_per_source=5)
    names = {s.source_name for s in scrapers}
    assert "SonDakika.com Şahinbey" in names
    assert "Habertürk Yerel Şahinbey" in names
    assert "Haberler.com Şahinbey" in names
    assert "DHA Şahinbey" in names
    assert "Haber Dairesi Şahinbey" in names
    assert "Türkiye Kritik Son Dakika Radarı (Google News)" in names


def test_national_critical_geo_filter_catches_major_shocks_and_rejects_routine_noise() -> None:
    profile = Settings(active_profile="sahinbey").load_tenant_profile()
    geo = GeoRelevanceFilter(profile)

    quake = geo.evaluate(
        title="İstanbul'da 6.2 büyüklüğünde şiddetli deprem meydana geldi!",
        content="AFAD merkez üssünü Marmara Denizi olarak açıkladı.",
    )
    assert quake.is_relevant is True
    assert quake.scope == "NATIONAL_CRITICAL"
    assert quake.district == "Türkiye"

    war = geo.evaluate(
        title="Son dakika: Bölgede savaş ilanı ve seferberlik kararı duyuruldu",
        content="Milli Güvenlik Kurulu acil toplandı.",
    )
    assert war.is_relevant is True
    assert war.scope == "NATIONAL_CRITICAL"
    assert war.district == "Türkiye"

    routine_istanbul = geo.evaluate(
        title="İstanbul'da E-5 karayolunda trafik kazası: 2 yaralı",
        content="Ekipler olay yerine sevk edildi.",
    )
    assert routine_istanbul.is_relevant is False
    assert routine_istanbul.scope == "IRRELEVANT"

    # Location badge formats cleanly as TÜRKİYE / SON DAKİKA
    art = ArtDirectionPackage(
        kicker="ACİL SON DAKİKA",
        headline_white="İSTANBUL'DA 6.2",
        headline_accent="ŞİDDETLİ DEPREM",
        subheadline="AFAD verilerine göre Marmara Denizi merkezli deprem çevre illerde hissedildi.",
        instagram_caption="İstanbul'da meydana gelen 6.2 büyüklüğündeki deprem sonrası gelişmeler.",
        hashtags=["#deprem", "#istanbul", "#sondakika"],
    )
    cls = EditorialClassification(
        category=EventCategory.HAVA,
        district="Türkiye",
        neighborhood=None,
        urgency_score=10,
        recommended_template=TemplateType.BREAKING_NEWS,
        recommended_theme=VisualTheme.CRIMSON_ALERT,
        reasoning="Tüm Türkiye'yi ilgilendiren kritik büyük deprem.",
    )
    payload = art.to_card_payload(classification=cls, background_image="/tmp/bg.jpg")
    assert payload.location_badge == "TÜRKİYE / SON DAKİKA"


class _DummyRenderer:
    async def render_card(
        self,
        payload: BaseCardPayload,
        output_dir: Path,
        filename_prefix: str,
    ) -> list[Path]:
        output_dir.mkdir(parents=True, exist_ok=True)
        out = output_dir / f"{filename_prefix}.png"
        out.write_bytes(b"PNG")
        return [out]


async def test_dha_cluster_keeps_story_swaps_agency_photo_to_ai_and_adds_source_credit(
    tmp_path: Path,
) -> None:
    profile = Settings(active_profile="sahinbey").load_tenant_profile()
    graph = NewsroomMultiAgentGraph(
        llm_client=DeterministicMockLLMClient(),
        image_generator=LocalAtmosphericBackgroundGenerator(width=320, height=240),
        tracer=LangfuseHttpTracer(),
    )
    producer = ProducePostFromClusterUseCase(graph=graph, renderer=_DummyRenderer())

    cluster = EventClusterEntity(
        canonical_title="Şahinbey Karataş'ta restoranda yangın çıktı",
        category=EventCategory.ASAYIS,
        district="Şahinbey",
        neighborhood="Karataş",
    )
    article = RawArticleEntity(
        source_id=uuid4(),
        external_id="dha_999",
        source_name="DHA Şahinbey",
        url="https://www.dha.com.tr/yerel-haberler/gaziantep/sahinbey/yangin-999",
        title="Şahinbey Karataş'ta restoranda yangın çıktı",
        content="İtfaiye ekipleri yangını kısa sürede kontrol altına aldı.",
        media_urls=["https://image.dha.com.tr/i/dha/75/0x408/agency_photo.jpg"],
    )

    pkg = await producer.execute(
        profile=profile,
        cluster=cluster,
        source_articles=[article],
        output_dir=tmp_path / "gen",
    )
    assert pkg.should_publish is True
    # Agency photo was dropped -> GenAI studio backdrop node MUST have executed!
    assert "genai_background" in pkg.executed_nodes
    assert "📰 Kaynak: DHA" in pkg.caption


async def test_regen_replaces_external_news_photo_with_fresh_ai_backdrop(tmp_path: Path) -> None:
    profile = Settings(active_profile="sahinbey").load_tenant_profile()
    repo = InMemoryPostRepository()
    workflow = EditorialPublishingUseCase(
        profile=profile,
        repository=repo,
        reviewer=DryRunTelegramNotifier(),
        publisher=DryRunInstagramPublisher(),
        renderer=_DummyRenderer(),
        llm_client=DeterministicMockLLMClient(),
        image_generator=LocalAtmosphericBackgroundGenerator(width=320, height=240),
        regen_output_dir=tmp_path / "regen",
    )
    out = await workflow.submit_post(
        cluster_id=uuid4(),
        title="Şahinbey'de Yeni Kütüphane Hizmete Girdi",
        category=EventCategory.BELEDIYE,
        template_type=TemplateType.BREAKING_NEWS,
        rendered_paths=[tmp_path / "init.png"],
        caption="Şahinbey'de yeni kütüphane açıldı.",
        urgency_score=7,
        template_payload={
            "background_image": "https://cdn.external-newspaper.com/suspect_watermark.jpg",
            "theme": VisualTheme.CRIMSON_ALERT.value,
        },
    )
    await workflow.handle_editor_action(out.post_id, "regen")
    variant_id = workflow.last_regenerated_post_id
    assert variant_id is not None and variant_id != out.post_id
    updated = await repo.get_post(variant_id)
    assert updated is not None
    new_bg = str(updated.template_payload.get("background_image", ""))
    assert not new_bg.startswith("http")
    assert Path(new_bg).exists()


def test_strict_freshness_gate_blocks_2024_archives_and_allows_today_articles() -> None:
    now_utc = datetime(2026, 12, 2, 0, 0, tzinfo=UTC)

    # 1. Habertürk 2024 archive article (Giriş: 14.02.2024) MUST be rejected!
    haberturk_old = """
    <html><body><article>
      <h1>Gaziantep'te dini nikahlı eşi ve üvey oğlunu öldüren şüpheli tutuklandı</h1>
      <div>Anadolu Ajansı Giriş: 14.02.2024 - 09:32</div>
    </article></body></html>
    """
    dt_old = extract_published_at_from_html(haberturk_old)
    assert dt_old is not None
    assert dt_old.year == 2024 and dt_old.month == 2 and dt_old.day == 14
    assert is_article_fresh(dt_old, now_utc=now_utc, max_age_hours=36) is False

    # 2. SonDakika fresh article with compact +0300 meta tag MUST pass!
    sondakika_fresh = """
    <html><head>
      <meta property="article:published_time" content="2026-12-01T16:31:27+0300" />
    </head><body></body></html>
    """
    dt_fresh = extract_published_at_from_html(sondakika_fresh)
    assert dt_fresh is not None
    assert is_article_fresh(dt_fresh, now_utc=now_utc, max_age_hours=36) is True

    # 3. Şahinbey Belediyesi Turkish month-name date (`01 Aralık, 2026` vs `24 Kasım, 2026`)
    muni_fresh = "<html><body><main><h1>Haber</h1><span>01 Aralık, 2026</span></main></body></html>"
    dt_muni_fresh = extract_published_at_from_html(muni_fresh)
    assert dt_muni_fresh is not None
    assert is_article_fresh(dt_muni_fresh, now_utc=now_utc, max_age_hours=36) is True

    muni_stale = "<html><body><main><h1>Eski</h1><span>24 Kasım, 2026</span></main></body></html>"
    dt_muni_stale = extract_published_at_from_html(muni_stale)
    assert dt_muni_stale is not None
    assert is_article_fresh(dt_muni_stale, now_utc=now_utc, max_age_hours=36) is False

    # 4. Thumbnail URL date extraction in HtmlListingScraper catches 2024 archive immediately
    url_dt = extract_date_from_url("https://im.haberturk.com/yerel_haber/2024/02/14/ver123.jpg")
    assert url_dt is not None and url_dt.year == 2024
    assert is_article_fresh(url_dt, now_utc=now_utc, max_age_hours=36) is False

    listing_html = """
    <html><body><main>
      <a href="/gaziantep-haberleri/eski-olay-123"
         title="Gaziantep Şahinbey'de 2024 arşiv haberi">
        <img data-src="https://im.haberturk.com/yerel_haber/2024/02/14/ver123.jpg" />
      </a>
    </main></body></html>
    """
    sc = HtmlListingScraper(
        source_name="Habertürk Yerel Şahinbey",
        listing_url="https://yerel-haberler.haberturk.com/gaziantep-haberleri/sahinbey",
        container_selector="main",
    )
    parsed_items = sc.parse_listing_html(listing_html)
    assert len(parsed_items) == 1
    assert parsed_items[0].has_verified_published_at is True
    assert (
        is_article_fresh(parsed_items[0].published_at, now_utc=now_utc, max_age_hours=36) is False
    )


async def test_placeholder_logo_blocker_and_curated_editorial_backdrops(tmp_path: Path) -> None:
    gnews_logo = (
        "https://lh3.googleusercontent.com/"
        "J6_coFbogxhRI9iM864NL_liGXvsQp2AupsKei7z0cNNfDvGUmWUy20nuUhkREQyrpY4bEeIBuc=s0-w300"
    )
    assert is_placeholder_or_logo_media(gnews_logo) is True
    assert is_placeholder_or_logo_media("https://example.com/assets/site-logo.png") is True
    assert is_placeholder_or_logo_media("https://example.com/favicon.ico") is True
    assert (
        is_placeholder_or_logo_media(
            "https://enerjiajansi.com.tr/wp-content/uploads/2026/11/gaziantep-elektrik.webp"
        )
        is False
    )

    gnews_wrapper = f'<html><head><meta property="og:image" content="{gnews_logo}" /></head></html>'
    imgs, _ = extract_opengraph_and_body(gnews_wrapper, base_url="https://news.google.com/rss/1")
    assert imgs == []

    # Curated Gaziantep backdrop library produces real 1080x900 photo JPEGs & rotates variants
    gen = LocalAtmosphericBackgroundGenerator(width=1080, height=900)
    b1 = await gen.generate_background(
        "[CATEGORY:ASAYIS] [VARIANT:0] 11 Yıllık Cinayet Zanlısı Yakalandı",
        tmp_path / "asayis_v0.jpg",
    )
    b2 = await gen.generate_background(
        "[CATEGORY:ASAYIS] [VARIANT:1] 11 Yıllık Cinayet Zanlısı Yakalandı",
        tmp_path / "asayis_v1.jpg",
    )
    assert b1.exists() and b2.exists()
    assert b1.read_bytes() != b2.read_bytes()
    assert b1.stat().st_size > 40_000  # Real photo detail, not flat low-entropy gradient
