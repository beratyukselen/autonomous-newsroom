"""Unit tests for composable visual card DTOs and theme palettes."""

from newsroom.application.dto import (
    BreakingNewsCardPayload,
    IconSummaryItem,
    InsetMedia,
    MemorialCardPayload,
    OutageBlockItem,
    PharmacyDutyPayload,
    PharmacyItem,
    UtilityOutagePayload,
    ViralCarouselPayload,
)
from newsroom.domain.enums import TemplateType, VisualTheme


def test_breaking_news_payload_resolves_crimson_palette() -> None:
    card = BreakingNewsCardPayload(
        kicker="GAZİANTEP'TE",
        headline_white="KENDİ FABRİKASINI",
        headline_accent="KUNDAKLAMIŞ!",
        subheadline="Gaziantep'te bir fabrikatör tutuklandı.",
        background_image="https://example.com/fire.jpg",
        inset=InsetMedia(
            image_url="https://example.com/suspect.jpg",
            caption_title="L.K.",
            caption_subtitle="Fabrika Sahibi",
        ),
        summary_items=[
            IconSummaryItem(
                icon="gavel",
                highlight_title="TCK 170 ve 158",
                body_text="maddeleri kapsamında tutuklandı.",
            )
        ],
    )
    assert card.template_type == TemplateType.BREAKING_NEWS
    assert card.palette.accent == "#FFD600"
    assert len(card.summary_items) == 1


def test_pharmacy_duty_adaptive_grid_columns() -> None:
    seven_items = [
        PharmacyItem(name=f"Eczane {i}", address="Karataş Mah.", phone="0342 000 00 00")
        for i in range(7)
    ]
    eight_items = [
        *seven_items,
        PharmacyItem(name="Eczane 8", address="Güneykent Mah.", phone="0342 111 11 11"),
    ]

    payload_7 = PharmacyDutyPayload(
        duty_start_label="28 EYLÜL PAZARTESİ AKŞAMINDAN",
        duty_end_label="29 EYLÜL SALI SABAHINA KADAR",
        pharmacies=seven_items,
    )
    assert payload_7.grid_columns == 3
    assert payload_7.show_filler_wish_card is True

    payload_8 = PharmacyDutyPayload(
        duty_start_label="3 EKİM CUMARTESİ AKŞAMINDAN",
        duty_end_label="4 EKİM PAZAR SABAHINA KADAR",
        pharmacies=eight_items,
    )
    assert payload_8.grid_columns == 2
    assert payload_8.show_filler_wish_card is False


def test_utility_outage_pagination_splits_into_carousel_slides() -> None:
    blocks = [
        OutageBlockItem(
            time_range="09:00 - 17:00",
            reason="ŞEBEKE İYİLEŞTİRME ÇALIŞMALARI",
            affected_streets=f"{100 + i} NOLU SOKAK",
        )
        for i in range(6)
    ]
    payload = UtilityOutagePayload(
        date_label="22 EYLÜL 2026",
        day_label="SALI",
        outages=blocks,
    )
    slides = payload.paginate_outages(max_per_slide=4)
    assert len(slides) == 2
    assert len(slides[0]) == 4
    assert len(slides[1]) == 2


def test_memorial_card_defaults_to_noir_theme() -> None:
    card = MemorialCardPayload(
        person_name="Ahmet Yılmaz",
        message_body="Merhuma Allah'tan rahmet, ailesine başsağlığı dileriz.",
    )
    assert card.theme == VisualTheme.NOIR_MEMORIAL
    assert card.palette.primary == "#27272A"


def test_viral_carousel_payload_validation() -> None:
    carousel = ViralCarouselPayload(
        cover_image="https://example.com/park.jpg",
        hook_headline="ŞAHİNTEPE PARKI'NDA AKIL ALMAZ OLAY!",
        hook_subheadline="GAZİANTEP'TE PARKTA GÖZALTI!",
        detail_lead="Şahintepe Mahallesi'nde gece saatlerinde hareketli dakikalar yaşandı.",
        detail_paragraphs=[
            "İhbar üzerine bölgeye polis ekipleri sevk edildi.",
            "Olayla ilgili soruşturma sürüyor.",
        ],
    )
    assert carousel.template_type == TemplateType.VIRAL_CAROUSEL
    assert len(carousel.detail_paragraphs) == 2
