"""Zero-DB JSON file repository implementing `PostRepositoryPort` for $0 serverless mode."""

import contextlib
import json
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID

from newsroom.domain.entities import GeneratedPostEntity
from newsroom.domain.enums import ApprovalStatus, EventCategory, TemplateType
from newsroom.domain.interfaces.publishers import DailyPublishStats
from newsroom.domain.rules import extract_source_key


def _parse_dt(value: str | None) -> datetime | None:
    if not value:
        return None
    dt = datetime.fromisoformat(value)
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


class JsonFilePostRepository:
    """File-backed `PostRepositoryPort` persisted on the `serverless-state` git branch.

    Stores post drafts, daily publish quota counters, seen article external IDs, and
    pending Telegram caption edit sessions with zero PostgreSQL or Redis dependency.
    """

    def __init__(self, state_path: Path = Path("state/newsroom_state.json")) -> None:
        self.state_path = state_path
        self._data: dict[str, Any] = self._load()

    def _default_state(self) -> dict[str, Any]:
        return {
            "version": 1,
            "posts": {},
            "seen_articles": {},
            "daily_markers": {},
            "pending_edits": {},
            "quiz_history": {"topics": [], "answers": []},
        }

    def _load(self) -> dict[str, Any]:
        if not self.state_path.exists():
            return self._default_state()
        try:
            loaded = json.loads(self.state_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                base = self._default_state()
                base.update(loaded)
                return base
        except (OSError, json.JSONDecodeError):
            pass
        return self._default_state()

    def _save(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.state_path.with_suffix(".json.tmp")
        tmp_path.write_text(
            json.dumps(self._data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        tmp_path.replace(self.state_path)

    # ------------------------------------------------------------------
    # Serverless deduplication, daily idempotency & pending edit helpers
    # ------------------------------------------------------------------

    def is_article_seen(self, external_id: str) -> bool:
        """Return True if an article URL/ID was already processed in an earlier cron run."""
        seen: dict[str, str] = self._data.setdefault("seen_articles", {})
        return external_id in seen

    def mark_articles_seen(self, external_ids: list[str], *, max_keep: int = 600) -> None:
        """Record processed article IDs and prune oldest entries beyond `max_keep`."""
        seen: dict[str, str] = self._data.setdefault("seen_articles", {})
        now_iso = datetime.now(UTC).isoformat()
        for ext_id in external_ids:
            if ext_id:
                seen[ext_id] = now_iso
        if len(seen) > max_keep:
            ordered = sorted(seen.items(), key=lambda pair: pair[1], reverse=True)[:max_keep]
            self._data["seen_articles"] = dict(ordered)
        self._save()

    def has_daily_marker(self, marker_key: str) -> bool:
        """Check whether a daily deterministic task (e.g. `pharmacy:20261201`) already ran."""
        markers: dict[str, str] = self._data.setdefault("daily_markers", {})
        return marker_key in markers

    def is_daily_marker_published(self, marker_key: str) -> bool:
        """Return True only when `marker_key` references a post actually published to Instagram."""
        markers: dict[str, str] = self._data.setdefault("daily_markers", {})
        post_id = markers.get(marker_key)
        if not post_id:
            return False
        posts: dict[str, dict[str, Any]] = self._data.get("posts", {})
        row = posts.get(post_id)
        if row is None:
            return False
        return bool(row.get("instagram_media_id"))

    def set_daily_marker(self, marker_key: str, value: str) -> None:
        """Record completion of a daily deterministic task and prune markers older than 30 days."""
        markers: dict[str, str] = self._data.setdefault("daily_markers", {})
        markers[marker_key] = value
        if len(markers) > 90:
            keys = sorted(markers.keys())[-90:]
            self._data["daily_markers"] = {k: markers[k] for k in keys}
        self._save()

    def set_pending_edit(self, chat_id: str, post_id: UUID) -> None:
        """Remember which post the editor is currently rewriting via Telegram reply."""
        pending: dict[str, str] = self._data.setdefault("pending_edits", {})
        pending[str(chat_id)] = str(post_id)
        self._save()

    def pop_pending_edit(self, chat_id: str) -> UUID | None:
        """Pop and return the active pending caption-edit post UUID for a Telegram chat."""
        pending: dict[str, str] = self._data.setdefault("pending_edits", {})
        raw = pending.pop(str(chat_id), None)
        if raw is None:
            return None
        self._save()
        return UUID(raw)

    def get_quiz_history(self) -> tuple[list[str], list[str]]:
        """Return `(recent_topics_newest_first, recent_answers)` for anti-repeat Quiz Reels."""
        history = self._data.setdefault("quiz_history", {"topics": [], "answers": []})
        raw_topics = history.get("topics") if isinstance(history, dict) else []
        raw_answers = history.get("answers") if isinstance(history, dict) else []
        topics = (
            [str(t) for t in raw_topics if str(t).strip()] if isinstance(raw_topics, list) else []
        )
        answers = (
            [str(a) for a in raw_answers if str(a).strip()] if isinstance(raw_answers, list) else []
        )
        return topics, answers

    def record_quiz_history(
        self,
        topic_key: str,
        answers: list[str],
        *,
        max_topics: int = 12,
        max_answers: int = 120,
    ) -> None:
        """Prepend the newly generated quiz topic & answers to prevent repetitive Reels."""
        recent_topics, recent_answers = self.get_quiz_history()
        updated_topics = [topic_key, *recent_topics][:max_topics]
        merged_answers: list[str] = []
        seen_lower: set[str] = set()
        for ans in [*answers, *recent_answers]:
            cleaned = ans.strip()
            key = cleaned.lower()
            if cleaned and key not in seen_lower:
                seen_lower.add(key)
                merged_answers.append(cleaned)
        self._data["quiz_history"] = {
            "topics": updated_topics,
            "answers": merged_answers[:max_answers],
        }
        self._save()

    def get_recent_editorial_history(
        self,
        *,
        limit: int = 5,
    ) -> tuple[list[str], list[EventCategory]]:
        """Return `(recent_source_keys, recent_categories)` newest-first for diversity rotation."""
        posts: dict[str, dict[str, Any]] = self._data.get("posts", {})
        rows: list[tuple[datetime, dict[str, Any]]] = []
        for row in posts.values():
            payload_meta = row.get("template_payload") or {}
            if (
                row.get("template_type")
                in {
                    TemplateType.PHARMACY_DUTY.value,
                    TemplateType.POWER_OUTAGE.value,
                }
                or payload_meta.get("is_story_only")
                or str(payload_meta.get("media_kind", "")).upper() == "REEL"
            ):
                continue
            if row.get("approval_status") == ApprovalStatus.REJECTED.value:
                continue
            ts = _parse_dt(row.get("created_at") or row.get("published_at"))
            if ts is not None:
                rows.append((ts, row))

        rows.sort(key=lambda pair: pair[0], reverse=True)
        source_keys: list[str] = []
        categories: list[EventCategory] = []
        for _, row in rows[:limit]:
            payload = row.get("template_payload") or {}
            src_urls = payload.get("source_urls") or []
            first_url = str(src_urls[0]) if isinstance(src_urls, list) and src_urls else None
            src_key = extract_source_key(url=first_url)
            if src_key != "unknown":
                source_keys.append(src_key)
            raw_cat = row.get("category") or payload.get("category")
            with contextlib.suppress(ValueError):
                categories.append(EventCategory(str(raw_cat)))
        return source_keys, categories

    def get_recent_post_titles(self, *, hours: int = 48) -> list[str]:
        """Return titles of non-utility posts created in the last `hours` for cross-run dedup."""
        cutoff = datetime.now(UTC) - timedelta(hours=hours)
        posts: dict[str, dict[str, Any]] = self._data.get("posts", {})
        titles: list[str] = []
        for row in posts.values():
            payload_meta = row.get("template_payload") or {}
            if (
                row.get("template_type")
                in {
                    TemplateType.PHARMACY_DUTY.value,
                    TemplateType.POWER_OUTAGE.value,
                }
                or payload_meta.get("is_story_only")
                or str(payload_meta.get("media_kind", "")).upper() == "REEL"
            ):
                continue
            ts = _parse_dt(row.get("created_at") or row.get("published_at"))
            if ts is None or ts < cutoff:
                continue
            payload = row.get("template_payload") or {}
            title = str(payload.get("title") or "").strip()
            if title:
                titles.append(title)
        return titles

    def get_recent_post_fingerprints(self, *, hours: int = 48) -> list[str]:
        """Return `title + lead summary` strings for 48h cross-outlet semantic dedup."""
        cutoff = datetime.now(UTC) - timedelta(hours=hours)
        posts: dict[str, dict[str, Any]] = self._data.get("posts", {})
        fingerprints: list[str] = []
        for row in posts.values():
            payload_meta = row.get("template_payload") or {}
            if (
                row.get("template_type")
                in {
                    TemplateType.PHARMACY_DUTY.value,
                    TemplateType.POWER_OUTAGE.value,
                }
                or payload_meta.get("is_story_only")
                or str(payload_meta.get("media_kind", "")).upper() == "REEL"
            ):
                continue
            ts = _parse_dt(row.get("created_at") or row.get("published_at"))
            if ts is None or ts < cutoff:
                continue
            payload = row.get("template_payload") or {}
            title = str(payload.get("title") or "").strip()
            raw_caption = str(row.get("caption") or "").strip()
            lead_parts = [
                p.strip()
                for p in raw_caption.split("\n\n")
                if p.strip() and not p.strip().startswith(("#", "📰"))
            ]
            lead_snippet = lead_parts[0][:220] if lead_parts else ""
            combined = f"{title}. {lead_snippet}".strip(". ") if title else lead_snippet
            if combined:
                fingerprints.append(combined)
        return fingerprints

    def prune_old_records(
        self,
        *,
        keep_days: int = 14,
        media_dir: Path | None = None,
    ) -> int:
        """Remove stale post records and orphan media files so the git state branch stays tiny."""
        cutoff = datetime.now(UTC) - timedelta(days=keep_days)
        posts: dict[str, dict[str, Any]] = self._data.setdefault("posts", {})
        kept: dict[str, dict[str, Any]] = {}
        active_files: set[str] = set()
        active_bg_files: set[str] = set()
        removed = 0

        for pid, row in posts.items():
            ts = _parse_dt(row.get("published_at") or row.get("created_at"))
            if ts is not None and ts < cutoff:
                removed += 1
                continue
            kept[pid] = row
            main_path = row.get("rendered_image_path")
            if isinstance(main_path, str):
                active_files.add(Path(main_path).name)
            payload = row.get("template_payload") or {}
            for p in payload.get("rendered_paths", []):
                if isinstance(p, str):
                    active_files.add(Path(p).name)
                    active_files.add(Path(p).with_suffix(".jpg").name)
            story_path = payload.get("story_image_path")
            if isinstance(story_path, str) and story_path:
                active_files.add(Path(story_path).name)
            video_path = payload.get("video_path")
            if isinstance(video_path, str) and video_path:
                active_files.add(Path(video_path).name)
            cover_path = payload.get("cover_image_path")
            if isinstance(cover_path, str) and cover_path:
                active_files.add(Path(cover_path).name)
            bg_path = payload.get("background_image")
            if (
                isinstance(bg_path, str)
                and bg_path
                and not bg_path.startswith(("http://", "https://"))
            ):
                active_bg_files.add(Path(bg_path).name)

        self._data["posts"] = kept
        self._save()

        if media_dir is not None and media_dir.exists():
            for child in media_dir.iterdir():
                if child.is_file() and child.name != ".gitkeep" and child.name not in active_files:
                    mtime = datetime.fromtimestamp(child.stat().st_mtime, tz=UTC)
                    if mtime < cutoff:
                        child.unlink(missing_ok=True)
            bg_dir = media_dir / "backgrounds"
            if bg_dir.is_dir():
                for child in bg_dir.iterdir():
                    if child.is_file() and child.name not in active_bg_files:
                        mtime = datetime.fromtimestamp(child.stat().st_mtime, tz=UTC)
                        if mtime < cutoff:
                            child.unlink(missing_ok=True)
        return removed

    # ------------------------------------------------------------------
    # `PostRepositoryPort` implementation
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_entity(row: dict[str, Any]) -> GeneratedPostEntity:
        return GeneratedPostEntity(
            id=UUID(str(row["id"])),
            cluster_id=UUID(str(row["cluster_id"])),
            template_type=TemplateType(str(row["template_type"])),
            template_payload=dict(row.get("template_payload") or {}),
            rendered_image_path=str(row["rendered_image_path"]),
            caption=str(row["caption"]),
            approval_status=ApprovalStatus(str(row["approval_status"])),
            instagram_media_id=(
                str(row["instagram_media_id"]) if row.get("instagram_media_id") else None
            ),
            published_at=_parse_dt(row.get("published_at")),
        )

    async def create_post(
        self,
        post: GeneratedPostEntity,
        *,
        category: EventCategory,
    ) -> GeneratedPostEntity:
        payload = dict(post.template_payload)
        payload.setdefault("category", category.value)
        posts: dict[str, dict[str, Any]] = self._data.setdefault("posts", {})
        posts[str(post.id)] = {
            "id": str(post.id),
            "cluster_id": str(post.cluster_id),
            "category": category.value,
            "template_type": post.template_type.value,
            "template_payload": payload,
            "rendered_image_path": post.rendered_image_path,
            "caption": post.caption,
            "approval_status": post.approval_status.value,
            "instagram_media_id": post.instagram_media_id,
            "published_at": post.published_at.isoformat() if post.published_at else None,
            "created_at": datetime.now(UTC).isoformat(),
        }
        self._save()
        return post

    async def get_post(self, post_id: UUID) -> GeneratedPostEntity | None:
        posts: dict[str, dict[str, Any]] = self._data.get("posts", {})
        row = posts.get(str(post_id))
        return self._row_to_entity(row) if row is not None else None

    async def get_post_category(self, post_id: UUID) -> EventCategory:
        posts: dict[str, dict[str, Any]] = self._data.get("posts", {})
        row = posts.get(str(post_id))
        if row is None:
            return EventCategory.BELEDIYE
        raw_cat = row.get("category") or (row.get("template_payload") or {}).get("category")
        try:
            return EventCategory(str(raw_cat))
        except ValueError:
            return EventCategory.BELEDIYE

    async def update_approval_status(
        self,
        post_id: UUID,
        status: ApprovalStatus,
    ) -> GeneratedPostEntity | None:
        posts: dict[str, dict[str, Any]] = self._data.get("posts", {})
        row = posts.get(str(post_id))
        if row is None:
            return None
        row["approval_status"] = status.value
        self._save()
        return self._row_to_entity(row)

    async def update_caption(
        self,
        post_id: UUID,
        new_caption: str,
    ) -> GeneratedPostEntity | None:
        posts: dict[str, dict[str, Any]] = self._data.get("posts", {})
        row = posts.get(str(post_id))
        if row is None:
            return None
        row["caption"] = new_caption.strip()
        self._save()
        return self._row_to_entity(row)

    async def update_rendered_media(
        self,
        post_id: UUID,
        *,
        rendered_image_path: str,
        template_type: TemplateType,
        template_payload: dict[str, object],
        caption: str | None = None,
    ) -> GeneratedPostEntity | None:
        posts: dict[str, dict[str, Any]] = self._data.get("posts", {})
        row = posts.get(str(post_id))
        if row is None:
            return None
        row["rendered_image_path"] = rendered_image_path
        row["template_type"] = template_type.value
        row["template_payload"] = dict(template_payload)
        if caption is not None:
            row["caption"] = caption.strip()
        self._save()
        return self._row_to_entity(row)

    async def mark_published(
        self,
        post_id: UUID,
        *,
        instagram_media_id: str,
        published_at: datetime | None = None,
    ) -> GeneratedPostEntity | None:
        posts: dict[str, dict[str, Any]] = self._data.get("posts", {})
        row = posts.get(str(post_id))
        if row is None:
            return None
        ts = published_at or datetime.now(UTC)
        row["instagram_media_id"] = instagram_media_id
        row["published_at"] = ts.isoformat()
        if row.get("approval_status") != ApprovalStatus.AUTO_APPROVED.value:
            row["approval_status"] = ApprovalStatus.APPROVED.value
        self._save()
        return self._row_to_entity(row)

    async def list_scheduled_posts(self, limit: int = 10) -> list[GeneratedPostEntity]:
        posts: dict[str, dict[str, Any]] = self._data.get("posts", {})
        scheduled = [
            self._row_to_entity(row)
            for row in posts.values()
            if row.get("approval_status") == ApprovalStatus.SCHEDULED.value
            and not row.get("instagram_media_id")
        ]
        scheduled.sort(
            key=lambda p: float(p.template_payload.get("explore_score", 0.0)),
            reverse=True,
        )
        return scheduled[:limit]

    async def get_today_publish_stats(
        self,
        *,
        since_utc: datetime,
    ) -> DailyPublishStats:
        posts: dict[str, dict[str, Any]] = self._data.get("posts", {})
        ai_count = 0
        pharmacy_count = 0
        categories: Counter[EventCategory] = Counter()
        last_published_at: datetime | None = None

        published_rows: list[tuple[datetime, dict[str, Any]]] = []
        for row in posts.values():
            if not row.get("instagram_media_id"):
                continue
            pub_dt = _parse_dt(row.get("published_at"))
            if pub_dt is not None and pub_dt >= since_utc:
                published_rows.append((pub_dt, row))

        published_rows.sort(key=lambda pair: pair[0], reverse=True)
        for pub_dt, row in published_rows:
            raw_cat = row.get("category") or (row.get("template_payload") or {}).get("category")
            try:
                cat = EventCategory(str(raw_cat))
            except ValueError:
                cat = EventCategory.BELEDIYE

            if row.get("template_type") == TemplateType.PHARMACY_DUTY.value or (
                cat == EventCategory.ECZANE
            ):
                pharmacy_count += 1
            elif (
                row.get("template_type") == TemplateType.POWER_OUTAGE.value
                or (row.get("template_payload") or {}).get("is_story_only")
                or str((row.get("template_payload") or {}).get("media_kind", "")).upper() == "REEL"
            ):
                continue
            else:
                if last_published_at is None:
                    last_published_at = pub_dt
                ai_count += 1
                categories[cat] += 1

        return DailyPublishStats(
            published_ai_today=ai_count,
            published_pharmacy_today=pharmacy_count,
            category_counts_today=dict(categories),
            last_published_at=last_published_at,
        )
