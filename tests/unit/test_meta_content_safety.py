"""Unit tests for the 3-layer Meta/Instagram Content Safety Shield & Turkish Sanitizer."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
import pytest

from newsroom.application.dto.agent_outputs import (
    ArtDirectionPackage,
    sanitize_card_payload_for_instagram,
)
from newsroom.application.dto.visual_cards import (
    BreakingNewsCardPayload,
    IconSummaryItem,
    ViralCarouselPayload,
)
from newsroom.application.use_cases.editorial_pipeline import ProducePostFromClusterUseCase
from newsroom.application.use_cases.publishing import EditorialPublishingUseCase
from newsroom.core.config import Settings
from newsroom.domain.content_safety import (
    SAFE_ASAYIS_IMAGE_PROMPT,
    evaluate_content_safety,
    sanitize_caption_for_instagram,
    sanitize_hashtags_for_instagram,
    sanitize_image_prompt_for_instagram,
    sanitize_text_for_instagram,
)
from newsroom.domain.entities import EventClusterEntity, RawArticleEntity
from newsroom.domain.enums import EventCategory, TemplateType, VisualTheme
from newsroom.infrastructure.ai.langfuse_tracer import create_llmops_tracer
from newsroom.infrastructure.ai.llm_clients import DeterministicMockLLMClient
from newsroom.infrastructure.ai.newsroom_graph import NewsroomMultiAgentGraph
from newsroom.infrastructure.db.post_repository import InMemoryPostRepository
from newsroom.infrastructure.publishers.instagram import DryRunInstagramPublisher
from newsroom.infrastructure.publishers.telegram_bot import DryRunTelegramNotifier
from newsroom.infrastructure.vision import create_image_generator


def _write_tiny_jpg(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.zeros((32, 32, 3), dtype=np.uint8)
    ok, enc = cv2.imencode(".jpg", img)
    assert ok
    path.write_bytes(enc.tobytes())
    return path


class _DummyRenderer:
    def __init__(self) -> None:
        self.rendered_count = 0

    async def render_card(
        self,
        *,
        payload: object,
        output_dir: Path,
        filename_prefix: str,
    ) -> list[Path]:
        self.rendered_count += 1
        return [_write_tiny_jpg(output_dir / f"{filename_prefix}.jpg")]


@pytest.mark.parametrize(
    ("headline", "expected_cat"),
    [
        (
            "Gaziantep'te Genç Kadın İntihar mı Etti? 6. Kattan Düşüp Ağır Yaralandı",
            "SUICIDE_SELF_HARM",
        ),
        ("Şahinbey'de genç adam intih*r girişiminde bulundu", "SUICIDE_SELF_HARM"),
        ("Üst geçitten atladı, ekipler sevk edildi", "SUICIDE_SELF_HARM"),
        ("Evinde canına kıydı, ailesi yasa boğuldu", "SUICIDE_SELF_HARM"),
        ("Gaziantep'te çocuk istismarı şüphelisi tutuklandı", "SEXUAL_VIOLENCE_EXPLICIT"),
        ("Şahinbey'de fuhuş operasyonu düzenlendi", "SEXUAL_VIOLENCE_EXPLICIT"),
        ("Cinsel saldırı suçundan gözaltına alındı", "SEXUAL_VIOLENCE_EXPLICIT"),
        ("Boğazını keserek vahşice saldırdı", "GRAPHIC_GORE_TERROR"),
    ],
)
def test_zero_tolerance_content_is_hard_blocked(headline: str, expected_cat: str) -> None:
    verdict = evaluate_content_safety(headline)
    assert verdict.action == "BLOCK"
    assert verdict.is_blocked is True
    assert expected_cat in verdict.categories
    assert verdict.matched_terms


@pytest.mark.parametrize(
    "safe_headline",
    [
        "Şahinbey'de inşaatta dengesini kaybeden işçi çatıdan düştü, hastaneye kaldırıldı",
        "Gaziantep FK Samsunspor deplasmanından 1 puanla döndü",
        "GASKİ duyurdu: Şahinbey'de 8 mahallede planlı su kesintisi",
        "Zabıta ekipleri tarihi geçmiş ürün satan fırını mühürledi",
        "Karataş'ta elektrik kesintisi meclis gündemine taşındı",
    ],
)
def test_normal_local_news_is_allowed_without_false_positives(safe_headline: str) -> None:
    verdict = evaluate_content_safety(safe_headline)
    assert verdict.action == "ALLOW"
    assert verdict.is_blocked is False


def test_turkish_journalistic_sanitizer_handles_real_headlines_with_case() -> None:
    # ALL CAPS headline preservation
    caps = sanitize_text_for_instagram("UYUŞTURUCU OPERASYONU")
    assert caps.text == "YASAKLI MADDE OPERASYONU"
    assert caps.was_modified

    # Real published Gaziantep headlines from Dec 18-21
    drug = sanitize_text_for_instagram(
        "Uyuşturucudan 17 yıl hapis cezası kesinleşen şahıs Gaziantep'te tutuklandı"
    )
    assert (
        drug.text == "Yasaklı maddeden 17 yıl hapis cezası kesinleşen şahıs Gaziantep'te tutuklandı"
    )

    murder = sanitize_text_for_instagram(
        "Gaziantep'te kadın cinayeti: Tartıştığı erkek tarafından öldürüldü"
    )
    assert "cinayet" not in murder.text.lower()
    assert "öldür" not in murder.text.lower()
    assert "acı olay" in murder.text.lower()
    assert "yaşamını yitirdi" in murder.text.lower()

    gun = sanitize_text_for_instagram(
        "Gaziantep'te 2 kişi evlerinde silahla vurulmuş halde ölü bulundu"
    )
    assert "silah" not in gun.text.lower()
    assert "ölü bulundu" not in gun.text.lower()
    assert "yaşamını yitirmiş halde bulundu" in gun.text.lower()

    knife = sanitize_text_for_instagram(
        "Gaziantep'teki Cinayet Davasında Çarpıcı Savunma: Bıçağı Tedbir İçin Aldım"
    )
    assert "cinayet" not in knife.text.lower()
    assert "bıçağı" not in knife.text.lower()
    assert "Ağır Ceza Davasında" in knife.text
    assert "Kesici aleti" in knife.text

    bet = sanitize_text_for_instagram("Yasa dışı bahis şebekesine dev operasyon")
    assert bet.text == "İzinsiz bahis şebekesine dev operasyon"


def test_hashtag_and_caption_and_image_prompt_sanitization() -> None:
    safe_tags, dropped = sanitize_hashtags_for_instagram(
        ["#gaziantep", "#cinayet", "#uyuşturucu", "#şahinbey", "#silah", "#asayiş"]
    )
    assert safe_tags == ["#gaziantep", "#şahinbey", "#asayiş"]
    assert dropped == ("#cinayet", "#uyuşturucu", "#silah")

    pkg = ArtDirectionPackage(
        headline_white="OPERASYON",
        headline_accent="17 YIL CEZA",
        subheadline="Detaylar açıklandı.",
        instagram_caption="Gaziantep'te büyük operasyon gerçekleşti.",
        hashtags=["#gaziantep", "#uyuşturucu", "#cinayet", "#şahinbey"],
    )
    merged = pkg.full_caption_with_hashtags()
    assert "#uyuşturucu" not in merged
    assert "#cinayet" not in merged
    assert "#gaziantep" in merged

    cap_res = sanitize_caption_for_instagram(
        "Şahinbey'de uyuşturucu satıcılarına operasyon!\n\n#gaziantep #uyuşturucu #şahinbey"
    )
    assert "yasaklı madde" in cap_res.text.lower()
    assert "#uyuşturucu" not in cap_res.text
    assert "#şahinbey" in cap_res.text

    unsafe_prompt = "Bloody crime scene with knife and pistol on dark asphalt, 35mm"
    assert sanitize_image_prompt_for_instagram(unsafe_prompt) == SAFE_ASAYIS_IMAGE_PROMPT

    clean_prompt = "Photorealistic snowfall over Gaziantep boulevard at dusk, no text"
    assert sanitize_image_prompt_for_instagram(clean_prompt) == clean_prompt


def test_card_payload_deep_sanitizer_cleans_ocr_fields() -> None:
    card = BreakingNewsCardPayload(
        theme=VisualTheme.CRIMSON_ALERT,
        kicker="CİNAYET DAVASI",
        headline_white="UYUŞTURUCU VE SİLAH",
        headline_accent="BIÇAKLI SALDIRI",
        subheadline="Şüpheli kurşun yağdırdı ve kaçtı.",
        background_image="bg.jpg",
        summary_items=[
            IconSummaryItem(
                icon="gavel",
                highlight_title="Cinayet Şüphelisi",
                body_text="Evde esrar ve tabanca ele geçirildi.",
            )
        ],
    )
    cleaned, notes = sanitize_card_payload_for_instagram(card)
    assert isinstance(cleaned, BreakingNewsCardPayload)
    assert notes
    dumped_lower = cleaned.model_dump_json().lower()
    for banned in ("uyuşturucu", "cinayet", "bıçak", "esrar", "tabanca", "kurşun"):
        assert banned not in dumped_lower

    carousel = ViralCarouselPayload(
        theme=VisualTheme.CRIMSON_ALERT,
        cover_image="bg.jpg",
        hook_headline="BIÇAKLI KAVGA ŞOKU",
        hook_subheadline="SON DAKİKA",
        detail_lead="Şüpheli bıçakla yaraladı.",
        detail_paragraphs=["Polis uyuşturucu ve tüfek buldu."],
    )
    cleaned_vc, _ = sanitize_card_payload_for_instagram(carousel)
    vc_lower = cleaned_vc.model_dump_json().lower()
    for banned in ("bıçak", "uyuşturucu", "tüfek"):
        assert banned not in vc_lower


@pytest.mark.asyncio
async def test_editorial_pipeline_pre_blocks_suicide_article_before_rendering(
    tmp_path: Path,
) -> None:
    profile = Settings().load_tenant_profile()
    graph = NewsroomMultiAgentGraph(
        llm_client=DeterministicMockLLMClient(),
        image_generator=create_image_generator(Settings()),
        tracer=create_llmops_tracer(Settings()),
    )
    renderer = _DummyRenderer()
    producer = ProducePostFromClusterUseCase(graph=graph, renderer=renderer)  # type: ignore[arg-type]

    cluster = EventClusterEntity(
        canonical_title="Gaziantep'te Genç Kadın İntihar mı Etti? 6. Kattan Düşüp Ağır Yaralandı",
        category=EventCategory.ASAYIS,
        district="Şahinbey",
    )
    article = RawArticleEntity(
        source_id=uuid4(),
        external_id="ext-suicide-1",
        title=cluster.canonical_title,
        content="Şahinbey Bey Mahallesi'nde genç kadın intihar şüphesiyle 6. kattan düştü.",
    )
    pkg = await producer.execute(
        profile=profile,
        cluster=cluster,
        source_articles=[article],
        output_dir=tmp_path,
    )
    assert pkg.should_publish is False
    assert pkg.skip_reason is not None
    assert "SUICIDE_SELF_HARM" in pkg.skip_reason
    assert renderer.rendered_count == 0


@pytest.mark.asyncio
async def test_publish_gate_blocks_zero_tolerance_and_sanitizes_legacy_draft(
    tmp_path: Path,
) -> None:
    profile = Settings().load_tenant_profile()
    repo = InMemoryPostRepository()
    reviewer = DryRunTelegramNotifier()
    publisher = DryRunInstagramPublisher()
    workflow = EditorialPublishingUseCase(
        profile=profile,
        repository=repo,
        reviewer=reviewer,
        publisher=publisher,
        regen_output_dir=tmp_path,
    )
    img = _write_tiny_jpg(tmp_path / "card.jpg")

    # 1. Pre-existing suicide draft MUST be blocked on both publish and publish_story
    blocked_out = await workflow.submit_post(
        cluster_id=uuid4(),
        title="Gaziantep'te İntihar Girişimi",
        category=EventCategory.ASAYIS,
        template_type=TemplateType.BREAKING_NEWS,
        rendered_paths=[img],
        caption="Şahinbey'de genç intihar girişiminde bulundu.",
        urgency_score=8,
    )
    pub_reply = await workflow.handle_editor_action(blocked_out.post_id, "publish")
    assert "Yayın Durduruldu" in pub_reply
    assert len(publisher.published_history) == 0

    ps_reply = await workflow.handle_editor_action(blocked_out.post_id, "publish_story")
    assert "Yayın Durduruldu" in ps_reply
    assert len(publisher.published_history) == 0

    # 2. Manual editor caption edit containing zero-tolerance word is rejected
    edit_blocked = await workflow.handle_editor_action(
        blocked_out.post_id,
        "edit",
        new_caption="Bu haberde intihar kelimesi var.",
    )
    assert "Kaydedilmedi" in edit_blocked

    # 3. Pre-existing drug/crime draft gets final caption sanitization before Meta publish
    soft_out = await workflow.submit_post(
        cluster_id=uuid4(),
        title="Şahinbey'de Operasyon",
        category=EventCategory.ASAYIS,
        template_type=TemplateType.BREAKING_NEWS,
        rendered_paths=[img],
        caption="Uyuşturucudan aranan şahıs yakalandı.\n\n#gaziantep #uyuşturucu #şahinbey",
        urgency_score=8,
    )
    ok_reply = await workflow.handle_editor_action(soft_out.post_id, "publish")
    assert "Instagram'da Yayınlandı" in ok_reply
    assert len(publisher.published_history) == 1
    sent_caption = publisher.published_history[0]["caption"]
    assert "yasaklı maddeden" in sent_caption.lower()
    assert "#uyuşturucu" not in sent_caption
