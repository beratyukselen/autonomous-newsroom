"""Unit tests for Telegram HITL editor bot components and EditorialPublishingUseCase."""

import importlib.util
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from uuid import uuid4

import pytest
from aiogram import Bot
from aiogram.exceptions import TelegramBadRequest, TelegramNetworkError
from aiogram.methods import SendMessage
from fastapi.testclient import TestClient

from newsroom.api.main import create_app
from newsroom.application.dto.visual_cards import BaseCardPayload
from newsroom.application.use_cases.publishing import (
    EditorialPublishingUseCase,
    select_next_visual_theme,
)
from newsroom.core.config import Settings
from newsroom.domain.enums import ApprovalStatus, EventCategory, TemplateType, VisualTheme
from newsroom.domain.interfaces.publishers import EditorialReviewRequest
from newsroom.infrastructure.ai.llm_clients import DeterministicMockLLMClient
from newsroom.infrastructure.db.post_repository import InMemoryPostRepository
from newsroom.infrastructure.publishers.instagram import DryRunInstagramPublisher
from newsroom.infrastructure.publishers.telegram_bot import (
    DryRunTelegramNotifier,
    EditorActionCallback,
    TelegramEditorNotifier,
    build_editor_keyboard,
    format_review_message,
    is_authorized_editor_chat,
)
from newsroom.infrastructure.scrapers import GaskiWaterOutageScraper
from newsroom.infrastructure.vision import LocalAtmosphericBackgroundGenerator


def test_editor_keyboard_six_buttons_respect_telegram_64_byte_limit() -> None:
    post_id = uuid4()
    kb = build_editor_keyboard(post_id)
    buttons = [btn for row in kb.inline_keyboard for btn in row]

    assert len(buttons) == 6
    actions = []
    for btn in buttons:
        assert btn.callback_data is not None
        assert len(btn.callback_data.encode("utf-8")) <= 64
        parsed = EditorActionCallback.unpack(btn.callback_data)
        assert parsed.post_id == post_id.hex
        actions.append(parsed.action)

    assert actions == ["publish", "publish_story", "queue", "regen", "edit", "reject"]


def test_format_review_message_escapes_html_and_shows_override() -> None:
    req = EditorialReviewRequest(
        post_id=uuid4(),
        title="Karataş'ta <Acil> Su & Elektrik Uyarısı",
        category=EventCategory.SU_KESINTISI,
        district="Şahinbey",
        neighborhood="Karataş",
        urgency_score=9,
        explore_score=92.0,
        template_type=TemplateType.BREAKING_NEWS,
        image_paths=[Path("output/card_1.png"), Path("output/card_2.png")],
        caption="Vatandaşlarımızın <dikkatine>!",
        source_urls=["https://gaski.gov.tr/duyuru?id=1&lang=tr"],
        is_breaking_override=True,
        next_slot_label="ACİL",
    )
    html_msg = format_review_message(req)

    assert "ACİL DURUM OVERRIDE" in html_msg
    assert "&lt;Acil&gt;" in html_msg
    assert "&amp;" in html_msg
    assert "92.0/100" in html_msg
    assert "2 slayt" in html_msg


def test_editor_chat_authorization_guard() -> None:
    assert is_authorized_editor_chat(123456789, "123456789") is True
    assert is_authorized_editor_chat("123456789", "123456789") is True
    assert is_authorized_editor_chat(999999999, "123456789") is False
    assert is_authorized_editor_chat(None, "123456789") is False
    assert is_authorized_editor_chat(123456789, "") is False


async def test_editorial_workflow_auto_publishes_pharmacy_and_sends_news_to_hitl() -> None:
    profile = Settings(active_profile="sahinbey").load_tenant_profile()
    repo = InMemoryPostRepository()
    reviewer = DryRunTelegramNotifier()
    publisher = DryRunInstagramPublisher()
    workflow = EditorialPublishingUseCase(
        profile=profile,
        repository=repo,
        reviewer=reviewer,
        publisher=publisher,
    )

    # 1. Fixed daily Pharmacy Duty card auto-publishes & notifies Telegram
    pharm_out = await workflow.submit_post(
        cluster_id=uuid4(),
        title="Şahinbey Nöbetçi Eczaneler",
        category=EventCategory.ECZANE,
        template_type=TemplateType.PHARMACY_DUTY,
        rendered_paths=["output/daily/pharmacy.png"],
        caption="Şahinbey bugünkü nöbetçi eczaneler #şahinbey",
        urgency_score=6,
    )
    assert pharm_out.approval_status == ApprovalStatus.AUTO_APPROVED
    assert pharm_out.published_result is not None
    assert len(publisher.published_history) == 1
    assert len(reviewer.status_messages) == 1
    assert "💊" in reviewer.status_messages[0]
    assert "https://instagram.com/p/" in reviewer.status_messages[0]

    # 1b. Official GASKİ water outage card also auto-publishes without consuming AI quota
    outage_out = await workflow.submit_post(
        cluster_id=uuid4(),
        title="1 Aralık 2026 — Şahinbey GASKİ Su Kesintisi",
        category=EventCategory.SU_KESINTISI,
        template_type=TemplateType.POWER_OUTAGE,
        rendered_paths=["output/daily/outage.png"],
        caption="Şahinbey Karataş su kesintisi duyurusu #şahinbey",
        urgency_score=8,
    )
    assert outage_out.approval_status == ApprovalStatus.AUTO_APPROVED
    assert outage_out.published_result is not None
    assert len(publisher.published_history) == 2
    assert len(reviewer.status_messages) == 2
    assert "💧" in reviewer.status_messages[1]
    assert len(reviewer.sent_requests) == 0

    stats = await repo.get_today_publish_stats(since_utc=workflow._today_start_utc())
    assert stats.published_pharmacy_today == 1
    assert stats.published_ai_today == 0
    assert stats.last_published_at is None

    # 2. High-priority AI breaking news routes to Telegram HITL review
    news_out = await workflow.submit_post(
        cluster_id=uuid4(),
        title="Karataş Tramvay Hattında Yoğunluk",
        category=EventCategory.TRAFIK,
        template_type=TemplateType.VIRAL_CAROUSEL,
        rendered_paths=["output/live_ai/slide1.png", "output/live_ai/slide2.png"],
        caption="Karataş hattında sabah saatlerinde yoğunluk yaşandı.",
        neighborhood="Karataş",
        urgency_score=8,
        source_count=3,
    )
    assert news_out.approval_status == ApprovalStatus.PENDING
    assert news_out.telegram_message_id == "dryrun_tg_1"
    assert news_out.explore_score == 90.0
    assert len(reviewer.sent_requests) == 1

    # 3. Low-urgency filler (< 5) is filtered automatically without bothering editor
    low_out = await workflow.submit_post(
        cluster_id=uuid4(),
        title="Rutin Toplantı Duyurusu",
        category=EventCategory.BELEDIYE,
        template_type=TemplateType.BREAKING_NEWS,
        rendered_paths=["output/live_ai/low.png"],
        caption="Kısa toplantı duyurusu.",
        urgency_score=3,
    )
    assert low_out.approval_status == ApprovalStatus.REJECTED
    assert low_out.telegram_message_id is None


async def test_editorial_workflow_hitl_actions_and_scheduled_queue_drain() -> None:
    profile = Settings(active_profile="sahinbey").load_tenant_profile()
    repo = InMemoryPostRepository()
    reviewer = DryRunTelegramNotifier()
    publisher = DryRunInstagramPublisher()
    regen_calls: list[str] = []

    async def fake_regen(pid: object) -> str:
        regen_calls.append(str(pid))
        return "🎨 Yeni görsel oluşturuldu!"

    workflow = EditorialPublishingUseCase(
        profile=profile,
        repository=repo,
        reviewer=reviewer,
        publisher=publisher,
        regenerate_hook=fake_regen,
    )

    out1 = await workflow.submit_post(
        cluster_id=uuid4(),
        title="Şahinbey Güreş Takımı Türkiye İkincisi",
        category=EventCategory.SPOR,
        template_type=TemplateType.BREAKING_NEWS,
        rendered_paths=["output/live_ai/gures.png"],
        caption="İlk taslak açıklama.",
        urgency_score=7,
        source_count=2,
    )
    # Edit caption
    edit_msg = await workflow.handle_editor_action(
        out1.post_id, "edit", new_caption="Güncellenmiş final açıklama #şahinbey"
    )
    assert "güncellendi" in edit_msg
    updated = await repo.get_post(out1.post_id)
    assert updated is not None and updated.caption == "Güncellenmiş final açıklama #şahinbey"

    # Regen hook
    regen_msg = await workflow.handle_editor_action(out1.post_id, "regen")
    assert "Yeni görsel" in regen_msg
    assert len(regen_calls) == 1

    # Queue for scheduled slot
    queue_msg = await workflow.handle_editor_action(out1.post_id, "queue")
    assert "sırasına eklendi" in queue_msg

    # Submit a second story and reject it
    out2 = await workflow.submit_post(
        cluster_id=uuid4(),
        title="İptal Edilecek Taslak",
        category=EventCategory.BELEDIYE,
        template_type=TemplateType.BREAKING_NEWS,
        rendered_paths=["output/live_ai/cancel.png"],
        caption="Reddedilecek.",
        urgency_score=6,
    )
    reject_msg = await workflow.handle_editor_action(out2.post_id, "reject")
    assert "reddedildi" in reject_msg

    # Submit a third higher-priority story and queue it too
    out3 = await workflow.submit_post(
        cluster_id=uuid4(),
        title="Şahinbey'de Yeni Alt Geçit Açılıyor",
        category=EventCategory.TRAFIK,
        template_type=TemplateType.VIRAL_CAROUSEL,
        rendered_paths=["output/live_ai/s1.png", "output/live_ai/s2.png"],
        caption="Yeni alt geçit açılıyor!",
        neighborhood="Akkent",
        urgency_score=8,
        source_count=3,
    )
    await workflow.handle_editor_action(out3.post_id, "queue")

    # Drain scheduled queue -> should publish the highest-Explore post (out3) first and defer out1
    base_time = datetime.now(UTC)
    drain1 = await workflow.publish_due_scheduled_posts(now_utc=base_time)
    assert drain1.checked == 2
    assert drain1.published == 1
    assert drain1.deferred == 1
    published_out3 = await repo.get_post(out3.post_id)
    assert published_out3 is not None and published_out3.instagram_media_id is not None

    # Drain 30 mins later -> cooldown (120m) blocks out1
    drain_cooldown = await workflow.publish_due_scheduled_posts(
        now_utc=base_time + timedelta(minutes=30)
    )
    assert drain_cooldown.published == 0
    assert drain_cooldown.deferred == 1

    # Drain 130 mins later -> cooldown elapsed, out1 publishes!
    drain2 = await workflow.publish_due_scheduled_posts(now_utc=base_time + timedelta(minutes=130))
    assert drain2.published == 1

    # Already-published post cannot be re-queued, rejected, or edited,
    # while `regen` remains allowed so editor can republish a fresh visual after deleting on IG.
    requeue_msg = await workflow.handle_editor_action(out3.post_id, "queue")
    assert "zaten yayınlanmış" in requeue_msg
    reject_pub_msg = await workflow.handle_editor_action(out3.post_id, "reject")
    assert "zaten yayınlanmış" in reject_pub_msg
    edit_pub_msg = await workflow.handle_editor_action(out3.post_id, "edit", new_caption="Yeni")
    assert "zaten yayınlanmış" in edit_pub_msg
    regen_pub_msg = await workflow.handle_editor_action(out3.post_id, "regen")
    assert "Yeni görsel" in regen_pub_msg

    # Check Telegram /status summary formatting
    status_text = await workflow.format_daily_status_summary(
        now_utc=base_time + timedelta(minutes=135)
    )
    assert "2/5" in status_text
    assert "@sahinbeysondakika" in status_text


def test_format_review_message_preserves_full_instagram_caption_and_hashtags() -> None:
    long_caption = (
        "💊 27 Kasım 2026 Cuma — Gaziantep Şahinbey Nöbetçi Eczaneleri\n\n"
        + (
            "Gaziantep Şahinbey ilçemizde vatandaşlarımızın acil ihtiyaçları için güncel liste. "
            * 12
        )
        + "\n\n#şahinbey #gaziantep #nöbetçieczane #şahinbeysondakika"
    )
    assert len(long_caption) > 1000
    req = EditorialReviewRequest(
        post_id=uuid4(),
        title="Şahinbey Nöbetçi Eczaneler",
        category=EventCategory.ECZANE,
        district="Şahinbey",
        neighborhood=None,
        urgency_score=8,
        explore_score=60.0,
        template_type=TemplateType.PHARMACY_DUTY,
        image_paths=[Path("output/live_test/pharmacy.jpg")],
        caption=long_caption,
        source_urls=["https://www.gaziantepeo.org.tr/nobetci-eczaneler"],
    )
    rendered = format_review_message(req)

    assert "#şahinbeysondakika" in rendered
    assert (
        long_caption.strip() in rendered
        or "#şahinbey #gaziantep #nöbetçieczane #şahinbeysondakika" in rendered
    )
    assert "..." not in rendered
    assert "Tam Metin" in rendered


def test_publishing_policy_api_endpoint() -> None:
    client = TestClient(create_app())
    resp = client.get("/api/v1/publishing/policy")
    assert resp.status_code == 200
    data = resp.json()
    assert data["max_daily_ai_posts"] == 5
    assert data["include_daily_pharmacy"] is True
    assert data["pharmacy_story_only"] is True
    assert data["min_gap_minutes"] == 120
    assert data["breaking_override_urgency"] == 9
    assert len(data["publish_slots"]) == 6
    assert "22:00" in data["publish_slots"]


class _StubCardRenderer:
    """Fast in-memory stub implementing `CardRendererPort` for regen workflow tests."""

    def __init__(self) -> None:
        self.rendered_payloads: list[BaseCardPayload] = []

    async def render_card(
        self,
        payload: BaseCardPayload,
        output_dir: Path,
        filename_prefix: str,
    ) -> list[Path]:
        self.rendered_payloads.append(payload)
        output_dir.mkdir(parents=True, exist_ok=True)
        out = output_dir / f"{filename_prefix}.png"
        out.write_bytes(b"PNG_STUB")
        return [out]


async def test_regen_button_builds_fresh_visual_variation_and_resends_to_telegram(
    tmp_path: Path,
) -> None:
    assert (
        select_next_visual_theme(
            VisualTheme.CRIMSON_ALERT,
            category=EventCategory.VEFAT_TAZIYE,
            template_type=TemplateType.MEMORIAL_CARD,
        )
        == VisualTheme.NOIR_MEMORIAL
    )

    profile = Settings(active_profile="sahinbey").load_tenant_profile()
    repo = InMemoryPostRepository()
    reviewer = DryRunTelegramNotifier()
    publisher = DryRunInstagramPublisher()
    stub_renderer = _StubCardRenderer()

    workflow = EditorialPublishingUseCase(
        profile=profile,
        repository=repo,
        reviewer=reviewer,
        publisher=publisher,
        renderer=stub_renderer,
        llm_client=DeterministicMockLLMClient(),
        image_generator=LocalAtmosphericBackgroundGenerator(width=320, height=240),
        regen_output_dir=tmp_path / "regen",
    )

    out = await workflow.submit_post(
        cluster_id=uuid4(),
        title="Şahinbey'de Yeni Spor Kompleksi Açıldı",
        category=EventCategory.SPOR,
        template_type=TemplateType.BREAKING_NEWS,
        rendered_paths=[tmp_path / "initial.png"],
        caption="Şahinbey'de gençler için yeni spor kompleksi hizmete girdi. #şahinbey",
        neighborhood="Karataş",
        urgency_score=7,
        template_payload={"theme": VisualTheme.CRIMSON_ALERT.value},
    )
    assert len(reviewer.sent_requests) == 1

    # 1st regen -> cycles theme CRIMSON_ALERT -> OCEAN_CIVIC, spawns new independent v1 post_id
    msg_v1 = await workflow.handle_editor_action(out.post_id, "regen")
    assert "v1" in msg_v1
    assert "OCEAN_CIVIC" in msg_v1
    assert len(stub_renderer.rendered_payloads) == 1
    assert stub_renderer.rendered_payloads[0].theme == VisualTheme.OCEAN_CIVIC
    assert len(reviewer.sent_requests) == 2
    v1_post_id = workflow.last_regenerated_post_id
    assert v1_post_id is not None and v1_post_id != out.post_id
    assert reviewer.sent_requests[-1].post_id == v1_post_id

    # 2nd regen from v1 -> cycles OCEAN_CIVIC -> EMERALD_GOOD, switches to VIRAL_CAROUSEL (v2)
    msg_v2 = await workflow.handle_editor_action(v1_post_id, "regen")
    assert "v2" in msg_v2
    assert "EMERALD_GOOD" in msg_v2
    assert stub_renderer.rendered_payloads[1].theme == VisualTheme.EMERALD_GOOD
    assert stub_renderer.rendered_payloads[1].template_type == TemplateType.VIRAL_CAROUSEL
    assert len(reviewer.sent_requests) == 3
    v2_post_id = workflow.last_regenerated_post_id
    assert v2_post_id is not None and v2_post_id != v1_post_id

    updated_v2 = await repo.get_post(v2_post_id)
    assert updated_v2 is not None
    assert "_v2.png" in updated_v2.rendered_image_path

    # Publishing v0 and then publishing v2 MUST succeed cleanly (independent post_ids!)
    pub_v0 = await workflow.handle_editor_action(out.post_id, "publish")
    assert "Yayınlandı" in pub_v0
    pub_v0_dup = await workflow.handle_editor_action(out.post_id, "publish")
    assert "zaten yayınlanmış" in pub_v0_dup
    assert "Görseli Yenile" in pub_v0_dup
    pub_v2 = await workflow.handle_editor_action(v2_post_id, "publish")
    assert "Yayınlandı" in pub_v2


async def test_telegram_notifier_retries_transient_connection_reset_with_fresh_session(
    tmp_path: Path,
) -> None:
    photo = tmp_path / "card.jpg"
    photo.write_bytes(b"\xff\xd8\xff\xe0FAKEJPEG")

    sessions_closed = 0
    photo_calls = 0
    message_calls = 0
    created_bots = 0

    class _FakeSession:
        async def close(self) -> None:
            nonlocal sessions_closed
            sessions_closed += 1

    class _FakeBot:
        def __init__(self) -> None:
            self.session = _FakeSession()

        async def send_photo(self, **kwargs: Any) -> SimpleNamespace:
            nonlocal photo_calls
            photo_calls += 1
            return SimpleNamespace(message_id=101)

        async def send_message(self, **kwargs: Any) -> SimpleNamespace:
            nonlocal message_calls
            message_calls += 1
            if message_calls == 1:
                raise TelegramNetworkError(
                    method=SendMessage(chat_id="12345", text="test"),
                    message="HTTP Client says - ClientConnectorError: [Connection reset by peer]",
                )
            return SimpleNamespace(message_id=777)

    def _factory(_token: str) -> Bot:
        nonlocal created_bots
        created_bots += 1
        return cast("Bot", _FakeBot())

    notifier = TelegramEditorNotifier(
        bot_token="123456:TESTTOKEN",
        editor_chat_id="12345",
        max_retries=3,
        retry_base_seconds=0.0,
        bot_factory=_factory,
    )
    # Long caption forces split photo + control message so we also verify photo is NOT duplicated
    long_caption = "Şahinbey son dakika haberi. " * 45
    req = EditorialReviewRequest(
        post_id=uuid4(),
        title="Şahinbey'de Kritik Gelişme",
        category=EventCategory.ASAYIS,
        district="Şahinbey",
        neighborhood="Karataş",
        urgency_score=8,
        explore_score=88.0,
        template_type=TemplateType.BREAKING_NEWS,
        image_paths=[photo],
        caption=long_caption,
    )

    msg_id = await notifier.send_for_approval(req)

    assert msg_id == "777"
    assert photo_calls == 1
    assert message_calls == 2
    assert created_bots == 3
    assert sessions_closed == 3


async def test_telegram_notifier_does_not_retry_permanent_bad_request() -> None:
    attempts = 0
    sessions_closed = 0

    class _FakeSession:
        async def close(self) -> None:
            nonlocal sessions_closed
            sessions_closed += 1

    class _FailingBot:
        def __init__(self) -> None:
            self.session = _FakeSession()

        async def send_message(self, **kwargs: Any) -> SimpleNamespace:
            nonlocal attempts
            attempts += 1
            raise TelegramBadRequest(
                method=SendMessage(chat_id="12345", text="bad"),
                message="Bad Request: can't parse entities",
            )

    notifier = TelegramEditorNotifier(
        bot_token="123456:TESTTOKEN",
        editor_chat_id="12345",
        max_retries=3,
        retry_base_seconds=0.0,
        bot_factory=lambda _token: cast("Bot", _FailingBot()),
    )

    with pytest.raises(TelegramBadRequest):
        await notifier.notify_status("<b>broken")

    assert attempts == 1
    assert sessions_closed == 1


async def test_serverless_cmd_outages_fails_open_when_gaski_times_out(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    runner_path = Path(__file__).resolve().parents[2] / "scripts" / "serverless_runner.py"
    spec = importlib.util.spec_from_file_location("serverless_runner_testmod", runner_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    async def _raise_timeout(self: GaskiWaterOutageScraper, district: str = "ŞAHİNBEY") -> None:
        raise RuntimeError(
            "Failed to fetch https://gaski.gov.tr/api/kesinti_list.php after 2 attempts:"
        )

    monkeypatch.setattr(GaskiWaterOutageScraper, "fetch_outage_card", _raise_timeout)

    await module.cmd_outages(tmp_path)

    captured = capsys.readouterr()
    assert "GASKİ API geçici olarak erişilemedi" in captured.out
