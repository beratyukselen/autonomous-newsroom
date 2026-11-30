"""Unit tests for the $0 serverless JsonFilePostRepository and state/media CDN URL resolution."""

from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

from newsroom.domain.entities import GeneratedPostEntity
from newsroom.domain.enums import ApprovalStatus, EventCategory, TemplateType
from newsroom.infrastructure.db import JsonFilePostRepository
from newsroom.infrastructure.publishers import resolve_public_media_urls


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
