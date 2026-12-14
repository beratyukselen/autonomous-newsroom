"""Unit tests for Instagram 9:16 Story reshare rendering and `publish_story` HITL workflow."""

import json
import os
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

import cv2
import httpx
import numpy as np
import pytest

from newsroom.application.use_cases.publishing import EditorialPublishingUseCase
from newsroom.core.config import Settings
from newsroom.domain.entities import GeneratedPostEntity
from newsroom.domain.enums import ApprovalStatus, EventCategory, TemplateType
from newsroom.domain.interfaces.publishers import PublishedMediaResult
from newsroom.infrastructure.db.json_state_repository import JsonFilePostRepository
from newsroom.infrastructure.db.post_repository import InMemoryPostRepository
from newsroom.infrastructure.publishers.instagram import (
    DryRunInstagramPublisher,
    MetaInstagramGraphPublisher,
)
from newsroom.infrastructure.publishers.telegram_bot import DryRunTelegramNotifier
from newsroom.infrastructure.renderer.jinja_compiler import JinjaSlideCompiler


def _write_tiny_image(path: Path, *, ext: str = ".jpg") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.zeros((40, 32, 3), dtype=np.uint8)
    img[:, :] = (30, 20, 180)
    ok, encoded = cv2.imencode(ext, img)
    assert ok
    path.write_bytes(encoded.tobytes())
    return path


class _StubStoryRenderer:
    """Fast offline StoryRendererPort stub that writes a valid PNG."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def render_story_reshare(
        self,
        *,
        post_image: Path | str,
        output_path: Path,
        instagram_handle: str,
        brand_name: str,
        location_badge: str | None = None,
        slide_count: int = 1,
        logo_path: str = "assets/logo.jpg",
        cta_primary: str | None = None,
        cta_secondary: str | None = None,
        footer_chip: str | None = None,
    ) -> Path:
        self.calls.append(
            {
                "post_image": str(post_image),
                "output_path": str(output_path),
                "instagram_handle": instagram_handle,
                "brand_name": brand_name,
                "location_badge": location_badge,
                "slide_count": slide_count,
                "logo_path": logo_path,
                "cta_primary": cta_primary,
                "cta_secondary": cta_secondary,
                "footer_chip": footer_chip,
            }
        )
        return _write_tiny_image(output_path, ext=".png")


def test_jinja_compiler_renders_9x16_story_reshare_html(tmp_path: Path) -> None:
    cover = _write_tiny_image(tmp_path / "card.jpg", ext=".jpg")
    compiler = JinjaSlideCompiler()

    html_single = compiler.compile_story_reshare(
        post_image=cover,
        instagram_handle="@sahinbeysondakika",
        brand_name="ŞAHİNBEY SON DAKİKA",
        location_badge="GAZİANTEP / ŞAHİNBEY",
        slide_count=1,
    )
    assert "sahinbeysondakika" in html_single
    assert "YENİ GÖNDERİ" in html_single
    assert "DETAYLAR PROFİLDE" in html_single
    assert "SON DAKİKA" in html_single
    assert "data:image/jpeg;base64," in html_single

    html_carousel = compiler.compile_story_reshare(
        post_image=cover,
        instagram_handle="@sahinbeysondakika",
        brand_name="ŞAHİNBEY SON DAKİKA",
        slide_count=2,
    )
    assert "1/2" in html_carousel
    assert "KAYDIRMALI GÖNDERİ" in html_carousel


async def test_meta_graph_publisher_story_uses_stories_media_type() -> None:
    calls: list[tuple[str, str, dict[str, Any] | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("authorization") == "Bearer secret-story-token"
        body = json.loads(request.content.decode("utf-8")) if request.content else None
        calls.append((request.method, request.url.path, body))

        if request.method == "POST" and request.url.path.endswith("/17841400001/media"):
            return httpx.Response(200, json={"id": "story_container_55"})
        if request.method == "GET" and request.url.path.endswith("/story_container_55"):
            return httpx.Response(200, json={"status_code": "FINISHED"})
        if request.method == "POST" and request.url.path.endswith("/17841400001/media_publish"):
            assert body == {"creation_id": "story_container_55"}
            return httpx.Response(200, json={"id": "ig_story_888"})
        if request.method == "GET" and request.url.path.endswith("/ig_story_888"):
            return httpx.Response(
                200, json={"permalink": "https://www.instagram.com/stories/sahinbeysondakika/888/"}
            )
        return httpx.Response(404, json={"error": "unexpected"})

    publisher = MetaInstagramGraphPublisher(
        access_token="secret-story-token",
        business_account_id="17841400001",
        poll_interval_seconds=0.0,
        transport=httpx.MockTransport(handler),
    )
    res = await publisher.publish_story("https://cdn.example.com/media/sahinbey_abc_story.jpg")

    assert res.dry_run is False
    assert res.media_id == "ig_story_888"
    assert calls[0][2] == {
        "media_type": "STORIES",
        "image_url": "https://cdn.example.com/media/sahinbey_abc_story.jpg",
    }

    with pytest.raises(ValueError, match="public HTTPS JPEG URL"):
        await publisher.publish_story("   ")


async def test_publish_story_action_publishes_feed_and_story_and_is_idempotent(
    tmp_path: Path,
) -> None:
    profile = Settings(active_profile="sahinbey").load_tenant_profile()
    profile.publishing.auto_approve_templates = []
    repo = InMemoryPostRepository()
    reviewer = DryRunTelegramNotifier()
    publisher = DryRunInstagramPublisher()
    story_renderer = _StubStoryRenderer()
    synced_paths: list[Path] = []

    async def _fake_cdn_sync(paths: Sequence[Path]) -> list[str]:
        synced_paths.extend(paths)
        return [f"https://cdn.test/media/{p.name}" for p in paths]

    workflow = EditorialPublishingUseCase(
        profile=profile,
        repository=repo,
        reviewer=reviewer,
        publisher=publisher,
        public_media_base_url="https://cdn.test/media",
        story_renderer=story_renderer,
        cdn_sync_hook=_fake_cdn_sync,
        regen_output_dir=tmp_path / "media",
    )

    feed_card = _write_tiny_image(tmp_path / "media" / "sahinbey_demo.jpg", ext=".jpg")
    outcome = await workflow.submit_post(
        cluster_id=uuid4(),
        title="Şahinbey'de önemli gelişme",
        category=EventCategory.ASAYIS,
        template_type=TemplateType.BREAKING_NEWS,
        rendered_paths=[feed_card],
        caption="Tam detaylı haber açıklaması.",
        district="Şahinbey",
        neighborhood="Karataş",
        urgency_score=8,
    )

    reply = await workflow.handle_editor_action(outcome.post_id, "publish_story")

    assert "Gönderi + Hikaye Yayınlandı" in reply
    assert len(publisher.published_history) == 2
    assert publisher.published_history[0]["is_carousel"] is False
    assert publisher.published_history[1]["is_story"] is True
    assert publisher.published_history[1]["image_url"].endswith("sahinbey_demo_story.jpg")
    assert len(story_renderer.calls) == 1
    assert story_renderer.calls[0]["location_badge"] == "ŞAHİNBEY / KARATAŞ"
    assert len(synced_paths) == 1
    assert synced_paths[0].name == "sahinbey_demo_story.jpg"
    assert synced_paths[0].exists()
    # Intermediate PNG was cleaned up after JPEG conversion
    assert not synced_paths[0].with_suffix(".png").exists()

    # Second tap is cleanly idempotent (neither feed nor story duplicated!)
    second_reply = await workflow.handle_editor_action(outcome.post_id, "publish_story")
    assert "zaten paylaşılmış" in second_reply
    assert len(publisher.published_history) == 2


async def test_publish_story_on_already_published_feed_only_posts_story(tmp_path: Path) -> None:
    profile = Settings(active_profile="sahinbey").load_tenant_profile()
    profile.publishing.auto_approve_templates = []
    repo = InMemoryPostRepository()
    publisher = DryRunInstagramPublisher()
    story_renderer = _StubStoryRenderer()

    workflow = EditorialPublishingUseCase(
        profile=profile,
        repository=repo,
        reviewer=DryRunTelegramNotifier(),
        publisher=publisher,
        story_renderer=story_renderer,
        regen_output_dir=tmp_path / "media",
    )

    feed_card = _write_tiny_image(tmp_path / "media" / "sahinbey_feed_first.jpg", ext=".jpg")
    outcome = await workflow.submit_post(
        cluster_id=uuid4(),
        title="Önce akışa giden haber",
        category=EventCategory.BELEDIYE,
        template_type=TemplateType.BREAKING_NEWS,
        rendered_paths=[feed_card],
        caption="Açıklama",
        urgency_score=7,
    )

    # First publish feed only
    await workflow.handle_editor_action(outcome.post_id, "publish")
    assert len(publisher.published_history) == 1

    # Later tap "Paylaş + Hikaye" -> skips feed, publishes ONLY Story!
    story_reply = await workflow.handle_editor_action(outcome.post_id, "publish_story")
    assert "Instagram Hikayesi Yayınlandı" in story_reply
    assert "zaten akışta yayındaydı" in story_reply
    assert len(publisher.published_history) == 2
    assert publisher.published_history[1]["is_story"] is True


async def test_publish_story_reports_partial_success_if_story_fails_after_feed(
    tmp_path: Path,
) -> None:
    class _StoryFailingPublisher(DryRunInstagramPublisher):
        async def publish_story(self, image_url: str) -> PublishedMediaResult:
            del image_url
            msg = "Transient Meta Story container timeout"
            raise RuntimeError(msg)

    profile = Settings(active_profile="sahinbey").load_tenant_profile()
    profile.publishing.auto_approve_templates = []
    repo = InMemoryPostRepository()
    workflow = EditorialPublishingUseCase(
        profile=profile,
        repository=repo,
        reviewer=DryRunTelegramNotifier(),
        publisher=_StoryFailingPublisher(),
        story_renderer=_StubStoryRenderer(),
        regen_output_dir=tmp_path / "media",
    )

    feed_card = _write_tiny_image(tmp_path / "media" / "sahinbey_partial.jpg", ext=".jpg")
    outcome = await workflow.submit_post(
        cluster_id=uuid4(),
        title="Kısmi başarı testi",
        category=EventCategory.TRAFIK,
        template_type=TemplateType.BREAKING_NEWS,
        rendered_paths=[feed_card],
        caption="Açıklama",
        urgency_score=8,
    )

    reply = await workflow.handle_editor_action(outcome.post_id, "publish_story")
    assert "Instagram Gönderisi Yayınlandı" in reply
    assert "Hikaye paylaşımı başarısız oldu" in reply
    assert "Transient Meta Story container timeout" in reply

    saved = await repo.get_post(outcome.post_id)
    assert saved is not None
    assert saved.instagram_media_id is not None
    assert saved.template_payload.get("story_media_id") is None


async def test_json_repo_pruning_keeps_active_story_jpeg(tmp_path: Path) -> None:
    media_dir = tmp_path / "media"
    feed_jpg = _write_tiny_image(media_dir / "sahinbey_active.jpg", ext=".jpg")
    story_jpg = _write_tiny_image(media_dir / "sahinbey_active_story.jpg", ext=".jpg")
    orphan_story_jpg = _write_tiny_image(media_dir / "sahinbey_old_story.jpg", ext=".jpg")

    old_ts = (datetime.now(UTC) - timedelta(days=30)).timestamp()
    os.utime(story_jpg, (old_ts, old_ts))
    os.utime(orphan_story_jpg, (old_ts, old_ts))

    repo = JsonFilePostRepository(tmp_path / "newsroom_state.json")
    post = GeneratedPostEntity(
        cluster_id=uuid4(),
        template_type=TemplateType.BREAKING_NEWS,
        template_payload={
            "title": "Aktif hikaye testi",
            "rendered_paths": [str(feed_jpg)],
            "story_image_path": str(story_jpg),
            "story_media_id": "ig_story_123",
        },
        rendered_image_path=str(feed_jpg),
        caption="Test",
        approval_status=ApprovalStatus.APPROVED,
        instagram_media_id="ig_feed_123",
    )
    await repo.create_post(post, category=EventCategory.ASAYIS)

    repo.prune_old_records(keep_days=14, media_dir=media_dir)
    assert story_jpg.exists()
    assert not orphan_story_jpg.exists()
