"""Unit tests for Celery Beat schedule parsing and task registration."""

import pytest

from newsroom.core.config import Settings
from newsroom.workers import build_beat_schedule, celery_app, parse_cron_expression
from newsroom.workers.tasks import (
    check_utility_outages_task,
    deduplicate_articles_task,
    generate_daily_pharmacy_card_task,
    ingest_news_feeds_task,
    publish_scheduled_posts_task,
)


def test_parse_cron_expression_valid_and_invalid() -> None:
    sched = parse_cron_expression("30 17 * * *")
    assert sched._orig_minute == "30"
    assert sched._orig_hour == "17"

    with pytest.raises(ValueError, match="5-field cron"):
        parse_cron_expression("30 17 *")


def test_beat_schedule_matches_sahinbey_profile() -> None:
    profile = Settings(active_profile="sahinbey").load_tenant_profile()
    beat = build_beat_schedule(profile)

    assert set(beat.keys()) == {
        "daily-pharmacy-duty",
        "daily-utility-outages",
        "breaking-news-scan",
        "publish-scheduled-posts",
    }
    assert beat["daily-pharmacy-duty"]["task"] == "newsroom.generate_daily_pharmacy_card"
    assert beat["daily-pharmacy-duty"]["schedule"]._orig_hour == "17"
    assert beat["daily-pharmacy-duty"]["schedule"]._orig_minute == "30"

    assert beat["daily-utility-outages"]["task"] == "newsroom.check_utility_outages"
    assert beat["daily-utility-outages"]["schedule"]._orig_hour == "8"
    assert beat["daily-utility-outages"]["schedule"]._orig_minute == "0"

    assert beat["breaking-news-scan"]["schedule"] == 300.0
    assert beat["publish-scheduled-posts"]["task"] == "newsroom.publish_scheduled_posts"
    assert beat["publish-scheduled-posts"]["schedule"] == 900.0
    assert celery_app.conf.timezone == "Europe/Istanbul"


def test_celery_tasks_registered() -> None:
    assert ingest_news_feeds_task.name == "newsroom.ingest_news_feeds"
    assert deduplicate_articles_task.name == "newsroom.deduplicate_articles"
    assert generate_daily_pharmacy_card_task.name == "newsroom.generate_daily_pharmacy_card"
    assert check_utility_outages_task.name == "newsroom.check_utility_outages"
    assert publish_scheduled_posts_task.name == "newsroom.publish_scheduled_posts"
