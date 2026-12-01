"""Unit tests for the $0 serverless JsonFilePostRepository and state/media CDN URL resolution."""

from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

import httpx

from newsroom.domain.entities import GeneratedPostEntity
from newsroom.domain.enums import ApprovalStatus, EventCategory, TemplateType
from newsroom.infrastructure.db import JsonFilePostRepository
from newsroom.infrastructure.publishers import (
    resolve_public_media_urls,
    sync_media_to_git_cdn,
    wait_for_cdn_urls,
)


async def test_json_file_post_repository_persists_across_reloads(tmp_path: Path) -> None:
    state_file = tmp_path / "newsroom_state.json"
    repo = JsonFilePostRepository(state_file)

    post = GeneratedPostEntity(
        cluster_id=uuid4(),
        template_type=TemplateType.BREAKING_NEWS,
        template_payload={"title": "Karataş'ta Yeni Park", "explore_score": 82.0},
        rendered_image_path="state/media/card_1.jpg",
        caption="İlk açıklama #şahinbey",
        approval_status=ApprovalStatus.PENDING,
    )
    await repo.create_post(post, category=EventCategory.BELEDIYE)
    await repo.update_caption(post.id, "Güncellenmiş açıklama #şahinbey")
    await repo.update_approval_status(post.id, ApprovalStatus.SCHEDULED)

    # Reload from disk into a fresh repository instance (simulating separate GitHub Actions run)
    reloaded = JsonFilePostRepository(state_file)
    fetched = await reloaded.get_post(post.id)
    assert fetched is not None
    assert fetched.caption == "Güncellenmiş açıklama #şahinbey"
    assert fetched.approval_status == ApprovalStatus.SCHEDULED
    assert await reloaded.get_post_category(post.id) == EventCategory.BELEDIYE

    scheduled = await reloaded.list_scheduled_posts()
    assert len(scheduled) == 1
    assert scheduled[0].id == post.id

    now = datetime.now(UTC)
    await reloaded.mark_published(post.id, instagram_media_id="ig_live_123", published_at=now)
    stats = await reloaded.get_today_publish_stats(since_utc=now - timedelta(hours=1))
    assert stats.published_ai_today == 1
    assert stats.published_pharmacy_today == 0
    assert stats.category_counts_today[EventCategory.BELEDIYE] == 1


def test_json_state_seen_articles_daily_markers_and_pending_edits(tmp_path: Path) -> None:
    state_file = tmp_path / "newsroom_state.json"
    repo = JsonFilePostRepository(state_file)

    assert repo.is_article_seen("https://gaziantep27.net/haber-1") is False
    repo.mark_articles_seen(["https://gaziantep27.net/haber-1", "https://telgraf.net/haber-2"])
    assert repo.is_article_seen("https://gaziantep27.net/haber-1") is True

    assert repo.has_daily_marker("pharmacy:20261201") is False
    repo.set_daily_marker("pharmacy:20261201", "post-abc")
    assert repo.has_daily_marker("pharmacy:20261201") is True

    pid = uuid4()
    repo.set_pending_edit("987654321", pid)

    reloaded = JsonFilePostRepository(state_file)
    assert reloaded.pop_pending_edit("987654321") == pid
    assert reloaded.pop_pending_edit("987654321") is None


def test_resolve_public_media_urls_strips_state_media_prefix_for_github_cdn() -> None:
    urls = resolve_public_media_urls(
        ["state/media/sahinbey_pharmacy_20261201.jpg"],
        public_media_base_url=(
            "https://raw.githubusercontent.com/beratyukselen/autonomous-newsroom/"
            "serverless-state/media"
        ),
    )
    assert urls == [
        "https://raw.githubusercontent.com/beratyukselen/autonomous-newsroom/"
        "serverless-state/media/sahinbey_pharmacy_20261201.jpg"
    ]


async def test_is_daily_marker_published_ignores_unpublished_hitl_drafts(tmp_path: Path) -> None:
    state_file = tmp_path / "newsroom_state.json"
    repo = JsonFilePostRepository(state_file)

    draft = GeneratedPostEntity(
        cluster_id=uuid4(),
        template_type=TemplateType.PHARMACY_DUTY,
        template_payload={"title": "Şahinbey Nöbetçi Eczaneler"},
        rendered_image_path="state/media/pharmacy.jpg",
        caption="Eczane listesi",
        approval_status=ApprovalStatus.PENDING,
    )
    await repo.create_post(draft, category=EventCategory.ECZANE)
    repo.set_daily_marker("pharmacy:20261201", str(draft.id))

    assert repo.has_daily_marker("pharmacy:20261201") is True
    assert repo.is_daily_marker_published("pharmacy:20261201") is False

    now = datetime.now(UTC)
    await repo.mark_published(draft.id, instagram_media_id="ig_pharm_1", published_at=now)
    assert repo.is_daily_marker_published("pharmacy:20261201") is True

    # Outage auto-publish also stays exempt from AI quota & cooldown
    outage = GeneratedPostEntity(
        cluster_id=uuid4(),
        template_type=TemplateType.POWER_OUTAGE,
        template_payload={"title": "GASKİ Su Kesintisi"},
        rendered_image_path="state/media/outage.jpg",
        caption="Su kesintisi",
        approval_status=ApprovalStatus.AUTO_APPROVED,
    )
    await repo.create_post(outage, category=EventCategory.SU_KESINTISI)
    await repo.mark_published(outage.id, instagram_media_id="ig_outage_1", published_at=now)

    stats = await repo.get_today_publish_stats(since_utc=now - timedelta(hours=1))
    assert stats.published_pharmacy_today == 1
    assert stats.published_ai_today == 0
    assert stats.last_published_at is None


async def test_wait_for_cdn_urls_retries_until_http_200_and_sync_noop_without_git(
    tmp_path: Path,
) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(404)
        return httpx.Response(200, headers={"content-type": "image/jpeg"})

    transport = httpx.MockTransport(handler)
    await wait_for_cdn_urls(
        ["https://raw.githubusercontent.com/org/repo/serverless-state/media/card.jpg"],
        poll_attempts=3,
        poll_interval_seconds=0.01,
        transport=transport,
    )
    assert calls == 2

    media_file = tmp_path / "media" / "card.jpg"
    media_file.parent.mkdir(parents=True)
    media_file.write_bytes(b"\xff\xd8\xff")
    urls = await sync_media_to_git_cdn(
        state_dir=tmp_path,
        media_paths=[media_file],
        public_media_base_url="https://raw.githubusercontent.com/org/repo/serverless-state/media",
    )
    assert urls == ["https://raw.githubusercontent.com/org/repo/serverless-state/media/card.jpg"]


async def test_recent_editorial_history_tracks_ai_sources_and_skips_pharmacy(
    tmp_path: Path,
) -> None:
    repo = JsonFilePostRepository(tmp_path / "newsroom_state.json")

    p1 = GeneratedPostEntity(
        cluster_id=uuid4(),
        template_type=TemplateType.PHARMACY_DUTY,
        template_payload={"source_urls": ["https://www.gaziantepeo.org.tr/nobetci-eczaneler"]},
        rendered_image_path="state/media/p1.jpg",
        caption="Eczane",
        approval_status=ApprovalStatus.AUTO_APPROVED,
    )
    p2 = GeneratedPostEntity(
        cluster_id=uuid4(),
        template_type=TemplateType.BREAKING_NEWS,
        template_payload={"source_urls": ["https://www.olaymedya.com/haber/1"]},
        rendered_image_path="state/media/p2.jpg",
        caption="Olay Medya haberi",
        approval_status=ApprovalStatus.PENDING,
    )
    p3 = GeneratedPostEntity(
        cluster_id=uuid4(),
        template_type=TemplateType.BREAKING_NEWS,
        template_payload={"source_urls": ["https://www.sahinbey.bel.tr/haber/1/2/x.aspx"]},
        rendered_image_path="state/media/p3.jpg",
        caption="Belediye haberi",
        approval_status=ApprovalStatus.PENDING,
    )
    await repo.create_post(p1, category=EventCategory.ECZANE)
    await repo.create_post(p2, category=EventCategory.ELEKTRIK)
    await repo.create_post(p3, category=EventCategory.BELEDIYE)

    sources, categories = repo.get_recent_editorial_history(limit=5)
    assert sources == ["sahinbey.bel.tr", "olaymedya.com"]
    assert categories == [EventCategory.BELEDIYE, EventCategory.ELEKTRIK]
