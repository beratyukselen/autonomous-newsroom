"""Celery application and profile-driven Beat scheduler configuration."""

from typing import Any

from celery import Celery
from celery.schedules import crontab

from newsroom.core.config import TenantProfile, get_settings


def parse_cron_expression(expr: str) -> Any:
    """Convert a 5-field cron string ('30 17 * * *') into a Celery `crontab`."""
    parts = expr.strip().split()
    if len(parts) != 5:
        msg = f"Expected 5-field cron expression, got: {expr!r}"
        raise ValueError(msg)
    minute, hour, day_of_month, month_of_year, day_of_week = parts
    return crontab(
        minute=minute,
        hour=hour,
        day_of_month=day_of_month,
        month_of_year=month_of_year,
        day_of_week=day_of_week,
    )


def parse_slot_time(slot_hhmm: str) -> Any:
    """Convert an Istanbul prime-time slot string ('08:30') into a daily Celery `crontab`."""
    parts = slot_hhmm.strip().split(":")
    if len(parts) != 2 or not all(p.isdigit() for p in parts):
        msg = f"Expected HH:MM slot format, got: {slot_hhmm!r}"
        raise ValueError(msg)
    hour_int, minute_int = int(parts[0]), int(parts[1])
    if not (0 <= hour_int <= 23 and 0 <= minute_int <= 59):
        msg = f"Slot out of 24h range: {slot_hhmm!r}"
        raise ValueError(msg)
    return crontab(minute=str(minute_int), hour=str(hour_int))


def build_beat_schedule(profile: TenantProfile) -> dict[str, dict[str, Any]]:
    """Build Celery Beat schedule dynamically from the active tenant profile."""
    schedules = profile.schedules
    pharmacy_cron = str(schedules.get("pharmacy_duty_cron", "30 17 * * *"))
    outage_cron = str(schedules.get("power_outage_cron", "0 8 * * *"))
    news_interval_min = int(schedules.get("breaking_news_interval_minutes", 5))
    publish_interval_min = int(schedules.get("scheduled_publish_interval_minutes", 15))

    beat: dict[str, dict[str, Any]] = {
        "daily-pharmacy-duty": {
            "task": "newsroom.generate_daily_pharmacy_card",
            "schedule": parse_cron_expression(pharmacy_cron),
            "kwargs": {"profile_id": profile.profile_id},
        },
        "daily-utility-outages": {
            "task": "newsroom.check_utility_outages",
            "schedule": parse_cron_expression(outage_cron),
            "kwargs": {"profile_id": profile.profile_id},
        },
        "breaking-news-scan": {
            "task": "newsroom.ingest_news_feeds",
            "schedule": float(news_interval_min * 60),
            "kwargs": {"profile_id": profile.profile_id},
        },
        "publish-scheduled-posts": {
            "task": "newsroom.publish_scheduled_posts",
            "schedule": float(publish_interval_min * 60),
            "kwargs": {"profile_id": profile.profile_id},
        },
    }

    for slot in profile.publishing.publish_slots:
        slug = slot.replace(":", "")
        beat[f"editorial-slot-{slug}"] = {
            "task": "newsroom.run_editorial_slot",
            "schedule": parse_slot_time(slot),
            "kwargs": {"profile_id": profile.profile_id, "max_posts": 1},
        }

    return beat


settings = get_settings()

celery_app = Celery(
    "newsroom",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
    include=["newsroom.workers.tasks"],
)

_beat_schedule: dict[str, dict[str, Any]] = {}
try:
    _active_profile = settings.load_tenant_profile()
    _beat_schedule = build_beat_schedule(_active_profile)
except FileNotFoundError:
    _beat_schedule = {}

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="Europe/Istanbul",
    enable_utc=False,
    task_track_started=True,
    beat_schedule=_beat_schedule,
)
