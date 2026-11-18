"""Unit tests for Phase 4 multi-agent structured Pydantic contracts."""

from newsroom.application.dto import (
    ArtDirectionPackage,
    BreakingNewsCardPayload,
    EditorialClassification,
    FactCheckSynthesis,
    IconSummaryItem,
    MemorialCardPayload,
    ViralCarouselPayload,
)
from newsroom.domain.enums import EventCategory, TemplateType, VisualTheme


def test_art_direction_converts_to_breaking_news_and_viral_carousel() -> None:
    art = ArtDirectionPackage(
        kicker="SON DAKİKA",
        headline_white="KARATAŞ'TA SOKAKTA",
        headline_accent="FABRİKA YANGINI!",
        subheadline="Gaziantep itfaiyesi 12 araçla alevlere müdahale etti.",
        summary_boxes=[
            IconSummaryItem(
                icon="flame",
                highlight_title="Saat 02:30",
                body_text="Depo kısmında yangın başladı.",
            )
        ],
        detail_paragraphs=[
            "İhbar üzerine çok sayıda itfaiye ve polis ekibi sevk edildi.",
            "Soğutma çalışmaları sürüyor.",
        ],
        instagram_caption="🚨 Karataş Mahallesi'nde fabrika yangını kontrol altında.",
        hashtags=["#şahinbey", "gaziantep"],
    )

    assert "#şahinbey #gaziantep" in art.full_caption_with_hashtags()

    cls_bn = EditorialClassification(
        category=EventCategory.ASAYIS,
        district="Şahinbey",
        neighborhood="Karataş",
        urgency_score=7,
        recommended_template=TemplateType.BREAKING_NEWS,
        recommended_theme=VisualTheme.CRIMSON_ALERT,
        reasoning="Yüksek yerel önem.",
    )
    bn_payload = art.to_card_payload(cls_bn, background_image="bg.jpg")
    assert isinstance(bn_payload, BreakingNewsCardPayload)
    assert bn_payload.location_badge == "ŞAHİNBEY / KARATAŞ"

    cls_vc = EditorialClassification(
        category=EventCategory.ASAYIS,
        district="Şahinbey",
        neighborhood="Şahintepe",
        urgency_score=9,
        recommended_template=TemplateType.VIRAL_CAROUSEL,
        recommended_theme=VisualTheme.CRIMSON_ALERT,
        reasoning="Yüksek merak ve okuma süresi potansiyeli.",
    )
    vc_payload = art.to_card_payload(cls_vc, background_image="bg.jpg")
    assert isinstance(vc_payload, ViralCarouselPayload)
    assert len(vc_payload.detail_paragraphs) == 2


def test_sensitive_memorial_flag_enforces_noir_memorial_card() -> None:
    cls_sensitive = EditorialClassification(
        category=EventCategory.VEFAT_TAZIYE,
        district="Şahinbey",
        urgency_score=8,
        # Even if template were mis-selected as BREAKING_NEWS, safety guard forces MEMORIAL!
        recommended_template=TemplateType.BREAKING_NEWS,
        recommended_theme=VisualTheme.CRIMSON_ALERT,
        is_sensitive_memorial=True,
        reasoning="Vefat haberi, saygılı siyah-gümüş şablon zorunlu.",
    )
    art = ArtDirectionPackage(
        headline_white="Mehmet Yılmaz",
        headline_accent="Emekli Öğretmen",
        subheadline="Merhuma Allah'tan rahmet dileriz.",
        detail_paragraphs=["Öğle namazına müteakip Nakıboğlu Camii"],
        instagram_caption="Başımız sağ olsun.",
    )
    payload = art.to_card_payload(cls_sensitive, background_image="")
    assert isinstance(payload, MemorialCardPayload)
    assert payload.theme == VisualTheme.NOIR_MEMORIAL


def test_fact_check_synthesis_validation() -> None:
    fc = FactCheckSynthesis(
        verified_summary="İki farklı yerel gazete Karataş'taki yangını doğruladı.",
        key_facts=["12 itfaiye aracı sevk edildi.", "Can kaybı yaşanmadı."],
        source_count=2,
        confidence_score=0.92,
    )
    assert fc.has_conflict is False
    assert fc.confidence_score == 0.92
