"""Unit and smoke tests for JinjaSlideCompiler and PlaywrightCardRenderer."""

import struct
from pathlib import Path

import pytest
from playwright.async_api import Error as PlaywrightError

from newsroom.application.dto.visual_cards import (
    BreakingNewsCardPayload,
    ComparisonCardPayload,
    IconSummaryItem,
    ImpactSummaryItem,
    InsetMedia,
    MemorialCardPayload,
    OutageBlockItem,
    PharmacyDutyPayload,
    PharmacyItem,
    PriceTierComparison,
    QuoteVoicePayload,
    UtilityOutagePayload,
    ViralCarouselPayload,
)
from newsroom.domain.enums import TemplateType, VisualTheme
from newsroom.infrastructure.renderer import (
    CANVAS_HEIGHT,
    CANVAS_WIDTH,
    JinjaSlideCompiler,
    PlaywrightCardRenderer,
)


def test_media_src_resolves_brand_logo_to_base64() -> None:
    compiler = JinjaSlideCompiler(templates_dir=Path("templates"))
    resolved = compiler._resolve_media_src("assets/logo.jpg")
    assert resolved.startswith("data:image/jpeg;base64,")
    assert len(resolved) > 1000


def test_media_src_preserves_remote_urls_and_handles_missing() -> None:
    compiler = JinjaSlideCompiler(templates_dir=Path("templates"))
    remote = "https://example.com/photo.jpg"
    assert compiler._resolve_media_src(remote) == remote
    assert compiler._resolve_media_src(None) == ""

    with pytest.raises(FileNotFoundError):
        compiler._resolve_media_src("assets/does_not_exist.png")


def test_compiler_renders_viral_carousel_and_paginated_outages(tmp_path: Path) -> None:
    (tmp_path / "viral_carousel.html").write_text(
        "<div>{{ slide_mode }}:{{ slide_number }}/{{ total_slides }}"
        ":{{ card.hook_headline }}</div>",
        encoding="utf-8",
    )
    (tmp_path / "power_outage.html").write_text(
        "<div>{{ slide_number }}/{{ total_slides }}:{{ page_outages|length }}"
        ":{{ is_continuation }}</div>",
        encoding="utf-8",
    )

    compiler = JinjaSlideCompiler(templates_dir=tmp_path)

    carousel = ViralCarouselPayload(
        cover_image="https://example.com/cover.jpg",
        hook_headline="ŞAHİNTEPE'DE OLAY!",
        hook_subheadline="DETAYLAR İKİNCİ SAYFADA",
        detail_lead="Gece saatlerinde hareketlilik yaşandı.",
        detail_paragraphs=["Polis ekipleri sevk edildi."],
    )
    carousel_slides = compiler.compile_slides(carousel)
    assert len(carousel_slides) == 2
    assert "cover:1/2:ŞAHİNTEPE" in carousel_slides[0]
    assert "detail:2/2:ŞAHİNTEPE" in carousel_slides[1]

    outages = UtilityOutagePayload(
        date_label="22 EYLÜL 2026",
        day_label="SALI",
        outages=[
            OutageBlockItem(
                time_range="09:00 - 17:00",
                reason="BAKIM",
                affected_streets=f"{i} NOLU SOKAK",
            )
            for i in range(5)
        ],
    )
    outage_slides = compiler.compile_slides(outages)
    assert len(outage_slides) == 2
    assert "1/2:4:False" in outage_slides[0]
    assert "2/2:1:True" in outage_slides[1]


def test_register_template_overrides_mapping(tmp_path: Path) -> None:
    (tmp_path / "custom.html").write_text("<h1>CUSTOM</h1>", encoding="utf-8")
    compiler = JinjaSlideCompiler(templates_dir=tmp_path)
    compiler.register_template(TemplateType.INFOGRAPHIC, "custom.html")
    assert compiler._registry[TemplateType.INFOGRAPHIC] == "custom.html"


def test_real_breaking_news_and_viral_carousel_templates_compile() -> None:
    compiler = JinjaSlideCompiler(templates_dir=Path("templates"))
    bn_card = BreakingNewsCardPayload(
        location_badge="ŞAHİNBEY / TÜRKTEPE",
        kicker="SON DAKİKA",
        headline_white="GECE YARISI SOKAKTA",
        headline_accent="SİLAH SESLERİ!",
        subheadline="Çok sayıda ekip sevk edildi.",
        background_image="https://example.com/scene.jpg",
        inset=InsetMedia(
            image_url="https://example.com/inset.jpg",
            caption_title="112 Acil",
            caption_subtitle="Müdahale edildi",
        ),
        summary_items=[
            IconSummaryItem(
                icon="pin",
                highlight_title="Türktepe Mah.",
                body_text="Olay yerinde inceleme başlatıldı.",
            )
        ],
    )
    bn_slides = compiler.compile_slides(bn_card)
    assert len(bn_slides) == 1
    assert "SİLAH SESLERİ!" in bn_slides[0]
    assert "Türktepe Mah." in bn_slides[0]

    vc_card = ViralCarouselPayload(
        cover_image="https://example.com/park.jpg",
        hook_headline="ŞAHİNTEPE PARKI'NDA HAREKETLİLİK!",
        hook_subheadline="EKİPLER BÖLGEDE!",
        detail_lead="Şahintepe Mahallesi'nde hareketli dakikalar yaşandı.",
        detail_paragraphs=["Polis ekipleri çevrede güvenlik önlemi aldı."],
    )
    vc_slides = compiler.compile_slides(vc_card)
    assert len(vc_slides) == 2
    assert "1/2" in vc_slides[0]
    assert "2/2" in vc_slides[1]
    assert "güvenlik önlemi" in vc_slides[1]


def test_real_pharmacy_and_outage_templates_compile() -> None:
    compiler = JinjaSlideCompiler(templates_dir=Path("templates"))

    pharmacies_7 = [
        PharmacyItem(
            name=f"ECZANE {i}",
            address="Karataş Mah. 103406 Nolu Cad.",
            phone="0 (342) 231-72-72",
        )
        for i in range(7)
    ]
    duty_7 = PharmacyDutyPayload(
        duty_start_label="18 KASIM AKŞAMINDAN",
        duty_end_label="19 KASIM SABAHINA KADAR",
        pharmacies=pharmacies_7,
    )
    duty_slides = compiler.compile_slides(duty_7)
    assert len(duty_slides) == 1
    assert "Sağlıklı Günler" in duty_slides[0]
    assert "ECZANE 6" in duty_slides[0]

    gaski = UtilityOutagePayload(
        theme=VisualTheme.OCEAN_CIVIC,
        utility_kind="SU",
        date_label="17 KASIM 2026",
        day_label="SALI",
        source_name="GASKİ",
        outages=[
            OutageBlockItem(
                time_range="08:30 - 15:00",
                reason="ANA İSALE ARIZASI",
                affected_streets="KARATAŞ VE GÜNEYKENT MAHALLELERİ",
            )
        ],
    )
    gaski_slides = compiler.compile_slides(gaski)
    assert len(gaski_slides) == 1
    assert "SU KESİNTİLERİ" in gaski_slides[0]
    assert "Kaynak: GASKİ" in gaski_slides[0]


def test_real_comparison_quote_and_memorial_templates_compile() -> None:
    compiler = JinjaSlideCompiler(templates_dir=Path("templates"))

    comp = ComparisonCardPayload(
        headline_white="TOPLU TAŞIMA ÜCRETLERİNE",
        headline_accent="ZAM GELDİ!",
        background_image="https://example.com/bus.jpg",
        tiers=[
            PriceTierComparison(
                tier_title="TAM BİLET",
                old_value="39,90 TL",
                new_value="45 TL",
                diff_badge="5,10 TL ZAM",
            )
        ],
        impact_items=[
            ImpactSummaryItem(
                icon="user",
                description="Günlük maliyet:",
                highlighted_value="90 TL",
            )
        ],
    )
    comp_slides = compiler.compile_slides(comp)
    assert len(comp_slides) == 1
    assert "TAM BİLET" in comp_slides[0]
    assert "90 TL" in comp_slides[0]

    quote = QuoteVoicePayload(
        theme=VisualTheme.EMERALD_GOOD,
        quote_text="Sokak aydınlatmaları 3 gündür yanmıyor.",
        speaker_name="Mahalle Sakinleri",
        speaker_role="Güneş Mahallesi",
    )
    quote_slides = compiler.compile_slides(quote)
    assert len(quote_slides) == 1
    assert "Mahalle Sakinleri" in quote_slides[0]

    memorial = MemorialCardPayload(
        person_name="Hacı Mehmet Özdemir",
        message_body="Merhuma Allah'tan rahmet dileriz.",
        funeral_info="Öğle namazına müteakip Nakıboğlu Camii",
    )
    mem_slides = compiler.compile_slides(memorial)
    assert len(mem_slides) == 1
    assert "BAŞIMIZ SAĞ OLSUN" in mem_slides[0]
    assert "Nakıboğlu Camii" in mem_slides[0]


async def test_playwright_renders_exact_1080x1350_png(tmp_path: Path) -> None:
    renderer = PlaywrightCardRenderer()
    sample_html = """
    <!DOCTYPE html>
    <html>
      <body style="margin:0;width:1080px;height:1350px;background:#0A0D14;color:#FFD600;
                   display:flex;align-items:center;justify-content:center;font-size:64px;font-family:sans-serif;">
        ŞAHİNBEY SON DAKİKA
      </body>
    </html>
    """
    try:
        paths = await renderer.render_html_slides(
            html_slides=[sample_html],
            output_dir=tmp_path,
            filename_prefix="smoke_card",
        )
    except PlaywrightError as exc:
        pytest.skip(f"Chromium binary not installed in this environment: {exc}")

    assert len(paths) == 1
    png_bytes = paths[0].read_bytes()
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    width, height = struct.unpack(">II", png_bytes[16:24])
    assert (width, height) == (CANVAS_WIDTH, CANVAS_HEIGHT)
