"""Unit tests for Telegram HITL editor bot components and EditorialPublishingUseCase."""

from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

from fastapi.testclient import TestClient

from newsroom.api.main import create_app
from newsroom.application.use_cases.publishing import EditorialPublishingUseCase
from newsroom.core.config import Settings
from newsroom.domain.enums import ApprovalStatus, EventCategory, TemplateType
from newsroom.domain.interfaces.publishers import EditorialReviewRequest
from newsroom.infrastructure.db.post_repository import InMemoryPostRepository
from newsroom.infrastructure.publishers.instagram import DryRunInstagramPublisher
from newsroom.infrastructure.publishers.telegram_bot import (
    DryRunTelegramNotifier,
    EditorActionCallback,
    build_editor_keyboard,
    format_review_message,
    is_authorized_editor_chat,
)


def test_editor_keyboard_five_buttons_respect_telegram_64_byte_limit() -> None:
    post_id = uuid4()
    kb = build_editor_keyboard(post_id)
    buttons = [btn for row in kb.inline_keyboard for btn in row]

    assert len(buttons) == 5
    actions = []
    for btn in buttons:
        assert btn.callback_data is not None
        assert len(btn.callback_data.encode("utf-8")) <= 64
        parsed = EditorActionCallback.unpack(btn.callback_data)
        assert parsed.post_id == post_id.hex
        actions.append(parsed.action)

    assert actions == ["publish", "queue", "regen", "edit", "reject"]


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

    # Already-published post cannot be re-queued, rejected, edited, or regenerated
    requeue_msg = await workflow.handle_editor_action(out3.post_id, "queue")
    assert "zaten yayınlanmış" in requeue_msg
    reject_pub_msg = await workflow.handle_editor_action(out3.post_id, "reject")
    assert "zaten yayınlanmış" in reject_pub_msg
    edit_pub_msg = await workflow.handle_editor_action(out3.post_id, "edit", new_caption="Yeni")
    assert "zaten yayınlanmış" in edit_pub_msg
    regen_pub_msg = await workflow.handle_editor_action(out3.post_id, "regen")
    assert "zaten yayınlanmış" in regen_pub_msg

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
    assert data["min_gap_minutes"] == 120
    assert data["breaking_override_urgency"] == 9
    assert len(data["publish_slots"]) == 5
