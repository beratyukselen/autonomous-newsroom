"""Application use case orchestrating Daily Quota, Telegram HITL Review & Instagram Publishing."""

import html
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID
from zoneinfo import ZoneInfo

import structlog

from newsroom.core.config import TenantProfile
from newsroom.domain.entities import GeneratedPostEntity
from newsroom.domain.enums import ApprovalStatus, EventCategory, TemplateType
from newsroom.domain.interfaces.publishers import (
    DailyPublishStats,
    EditorialReviewPort,
    EditorialReviewRequest,
    InstagramPublisherPort,
    PostRepositoryPort,
    PublishedMediaResult,
)
from newsroom.domain.rules import (
    EditorialCandidate,
    QuotaDecision,
    evaluate_daily_quota,
)
from newsroom.infrastructure.publishers.instagram import (
    DryRunInstagramPublisher,
    resolve_public_media_urls,
)
from newsroom.infrastructure.publishers.telegram_bot import EditorActionName

logger = structlog.get_logger(__name__)

RegenerateHook = Callable[[UUID], Awaitable[str]]


@dataclass(frozen=True, slots=True)
class SubmissionOutcome:
    """Result of submitting a rendered post into the HITL / Auto-Publish workflow."""

    post_id: UUID
    approval_status: ApprovalStatus
    explore_score: float
    quota_decision: QuotaDecision
    telegram_message_id: str | None = None
    published_result: PublishedMediaResult | None = None


@dataclass(frozen=True, slots=True)
class ScheduledDrainReport:
    """Summary returned by the periodic scheduled-queue publisher job."""

    checked: int
    published: int
    deferred: int
    errors: list[str] = field(default_factory=list)
    published_media_ids: list[str] = field(default_factory=list)


class EditorialPublishingUseCase:
    """Coordinates Explore quota rules, Telegram HITL approvals, and Instagram publishing."""

    def __init__(
        self,
        *,
        profile: TenantProfile,
        repository: PostRepositoryPort,
        reviewer: EditorialReviewPort,
        publisher: InstagramPublisherPort,
        public_media_base_url: str = "",
        regenerate_hook: RegenerateHook | None = None,
    ) -> None:
        self.profile = profile
        self.repository = repository
        self.reviewer = reviewer
        self.publisher = publisher
        self.public_media_base_url = public_media_base_url
        self.regenerate_hook = regenerate_hook

    def _today_start_utc(self, now_utc: datetime | None = None) -> datetime:
        """Compute midnight of the tenant's local timezone converted to UTC."""
        current_utc = now_utc or datetime.now(UTC)
        tz = ZoneInfo(self.profile.timezone)
        local_now = current_utc.astimezone(tz)
        local_midnight = local_now.replace(hour=0, minute=0, second=0, microsecond=0)
        return local_midnight.astimezone(UTC)

    @staticmethod
    def _minutes_since_last(
        stats: DailyPublishStats,
        now_utc: datetime | None = None,
    ) -> float | None:
        if stats.last_published_at is None:
            return None
        current = now_utc or datetime.now(UTC)
        last = stats.last_published_at
        if last.tzinfo is None:
            last = last.replace(tzinfo=UTC)
        return max(0.0, (current - last).total_seconds() / 60.0)

    def _extract_image_paths(self, post: GeneratedPostEntity) -> list[str]:
        stored = post.template_payload.get("rendered_paths")
        if isinstance(stored, list) and stored:
            return [str(item) for item in stored]
        return [post.rendered_image_path]

    async def _publish_entity(self, post: GeneratedPostEntity) -> PublishedMediaResult:
        allow_fallback = isinstance(self.publisher, DryRunInstagramPublisher)
        image_urls = resolve_public_media_urls(
            self._extract_image_paths(post),
            self.public_media_base_url,
            allow_local_fallback=allow_fallback,
            convert_local_png_to_jpeg=not allow_fallback,
        )
        result = await self.publisher.publish_post(image_urls, post.caption)
        await self.repository.mark_published(
            post.id,
            instagram_media_id=result.media_id,
            published_at=result.published_at,
        )
        return result

    async def submit_post(
        self,
        *,
        cluster_id: UUID,
        title: str,
        category: EventCategory,
        template_type: TemplateType,
        rendered_paths: Sequence[Path | str],
        caption: str,
        district: str | None = None,
        neighborhood: str | None = None,
        urgency_score: int = 6,
        source_count: int = 1,
        has_real_media: bool = True,
        source_urls: Sequence[str] = (),
        template_payload: dict[str, Any] | None = None,
        now_utc: datetime | None = None,
    ) -> SubmissionOutcome:
        """Persist a rendered post, evaluate daily quota, and auto-publish or send to Telegram."""
        paths = [Path(p) for p in rendered_paths]
        if not paths:
            msg = "submit_post requires at least one rendered PNG path."
            raise ValueError(msg)

        policy = self.profile.publishing
        resolved_district = district or self.profile.region.primary_district
        is_utility_exempt = (
            template_type == TemplateType.PHARMACY_DUTY or category == EventCategory.ECZANE
        )
        candidate = EditorialCandidate(
            cluster_id=str(cluster_id),
            category=category,
            urgency_score=urgency_score,
            source_count=source_count,
            has_real_media=has_real_media,
            is_primary_district=(
                resolved_district.lower() == self.profile.region.primary_district.lower()
            ),
            has_neighborhood_match=bool(neighborhood),
            is_utility_exempt=is_utility_exempt,
        )

        stats = await self.repository.get_today_publish_stats(
            since_utc=self._today_start_utc(now_utc)
        )
        decision = evaluate_daily_quota(
            candidate,
            published_ai_today=stats.published_ai_today,
            category_counts_today=stats.category_counts_today,
            minutes_since_last_post=self._minutes_since_last(stats, now_utc),
            policy=policy,
        )

        auto_approve = template_type.value in set(policy.auto_approve_templates)
        initial_status = ApprovalStatus.AUTO_APPROVED if auto_approve else ApprovalStatus.PENDING

        payload_meta: dict[str, Any] = dict(template_payload or {})
        payload_meta.update(
            {
                "title": title,
                "category": category.value,
                "district": resolved_district,
                "neighborhood": neighborhood,
                "urgency_score": urgency_score,
                "explore_score": decision.explore_score,
                "source_count": source_count,
                "has_real_media": has_real_media,
                "rendered_paths": [str(p) for p in paths],
                "source_urls": list(source_urls),
            }
        )

        entity = GeneratedPostEntity(
            cluster_id=cluster_id,
            template_type=template_type,
            template_payload=payload_meta,
            rendered_image_path=str(paths[0]),
            caption=caption,
            approval_status=initial_status,
        )
        saved = await self.repository.create_post(entity, category=category)

        # Path 1: Deterministic routine templates (e.g. PHARMACY_DUTY) auto-publish immediately
        if auto_approve and decision.allowed:
            published_res = await self._publish_entity(saved)
            mode_tag = " [DRY-RUN]" if published_res.dry_run else ""
            await self.reviewer.notify_status(
                f"💊 <b>Otomatik Yayınlandı{mode_tag}:</b> {title}\n"
                f"🆔 Media ID: <code>{published_res.media_id}</code>"
            )
            return SubmissionOutcome(
                post_id=saved.id,
                approval_status=ApprovalStatus.AUTO_APPROVED,
                explore_score=decision.explore_score,
                quota_decision=decision,
                published_result=published_res,
            )

        # Path 2: Filter out low-urgency stories below minimum Explore threshold
        if urgency_score < policy.min_explore_urgency and not is_utility_exempt:
            await self.repository.update_approval_status(saved.id, ApprovalStatus.REJECTED)
            logger.info(
                "publishing.filtered_low_urgency",
                post_id=str(saved.id),
                urgency_score=urgency_score,
                min_urgency=policy.min_explore_urgency,
            )
            return SubmissionOutcome(
                post_id=saved.id,
                approval_status=ApprovalStatus.REJECTED,
                explore_score=decision.explore_score,
                quota_decision=decision,
            )

        # Path 3: Send to Telegram Human-in-the-Loop Editor for approval/queue/edit/reject
        review_req = EditorialReviewRequest(
            post_id=saved.id,
            title=title,
            category=category,
            district=resolved_district,
            neighborhood=neighborhood,
            urgency_score=urgency_score,
            explore_score=decision.explore_score,
            template_type=template_type,
            image_paths=paths,
            caption=caption,
            source_urls=list(source_urls),
            is_breaking_override=decision.is_breaking_override,
            next_slot_label=decision.next_slot_label,
        )
        tg_msg_id = await self.reviewer.send_for_approval(review_req)
        return SubmissionOutcome(
            post_id=saved.id,
            approval_status=ApprovalStatus.PENDING,
            explore_score=decision.explore_score,
            quota_decision=decision,
            telegram_message_id=tg_msg_id,
        )

    async def handle_editor_action(
        self,
        post_id: UUID,
        action: EditorActionName,
        *,
        new_caption: str | None = None,
    ) -> str:
        """Process an editor decision triggered via Telegram inline keyboard or text reply."""
        post = await self.repository.get_post(post_id)
        if post is None:
            return f"⚠️ Gönderi bulunamadı: <code>{post_id}</code>"

        if action == "reject":
            if post.instagram_media_id:
                return (
                    f"ℹ️ Bu gönderi zaten yayınlanmış (Media ID: "
                    f"<code>{post.instagram_media_id}</code>), reddedilemez."
                )
            await self.repository.update_approval_status(post_id, ApprovalStatus.REJECTED)
            return "❌ Gönderi reddedildi ve arşive kaldırıldı."

        if action == "queue":
            if post.instagram_media_id:
                return (
                    f"ℹ️ Bu gönderi zaten yayınlanmış (Media ID: "
                    f"<code>{post.instagram_media_id}</code>), tekrar sıraya eklenmedi."
                )
            await self.repository.update_approval_status(post_id, ApprovalStatus.SCHEDULED)
            stats = await self.repository.get_today_publish_stats(since_utc=self._today_start_utc())
            slots = self.profile.publishing.publish_slots
            next_slot = (
                slots[stats.published_ai_today]
                if stats.published_ai_today < len(slots)
                else "yarınki ilk slot"
            )
            return (
                f"⏰ Gönderi yayın sırasına eklendi! "
                f"Hedef slot: <b>{next_slot}</b> "
                f"(Bugünkü kota: {stats.published_ai_today}/"
                f"{self.profile.publishing.max_daily_ai_posts})."
            )

        if action == "edit":
            if post.instagram_media_id:
                return (
                    f"ℹ️ Bu gönderi zaten yayınlanmış (Media ID: "
                    f"<code>{post.instagram_media_id}</code>), düzenlenemez."
                )
            if not new_caption or not new_caption.strip():
                return "⚠️ Yeni açıklama boş olamaz."
            cleaned_caption = new_caption.strip()
            await self.repository.update_caption(post_id, cleaned_caption)
            return (
                "✏️ <b>Açıklama güncellendi (Tam Metin):</b>\n\n"
                f"<i>{html.escape(cleaned_caption)}</i>\n\n"
                "Aşağıdaki butonlardan hemen paylaşabilir veya sıraya ekleyebilirsin."
            )

        if action == "regen":
            if post.instagram_media_id:
                return (
                    f"ℹ️ Bu gönderi zaten yayınlanmış (Media ID: "
                    f"<code>{post.instagram_media_id}</code>), yenilenemez."
                )
            if self.regenerate_hook is not None:
                return await self.regenerate_hook(post_id)
            await self.repository.update_approval_status(post_id, ApprovalStatus.PENDING)
            return "🎨 Görsel/metin yenileme isteği sıraya alındı."

        if action == "publish":
            if post.instagram_media_id:
                return (
                    f"ℹ️ Bu gönderi zaten yayınlanmış (Media ID: "
                    f"<code>{post.instagram_media_id}</code>)."
                )
            published = await self._publish_entity(post)
            mode_tag = " (DRY-RUN)" if published.dry_run else ""
            link_line = f"\n🔗 {published.permalink}" if published.permalink else ""
            return (
                f"✅ <b>Instagram'da Yayınlandı{mode_tag}!</b>\n"
                f"🆔 Media ID: <code>{published.media_id}</code>{link_line}"
            )

        return f"⚠️ Bilinmeyen işlem: {action}"

    async def publish_due_scheduled_posts(
        self,
        *,
        now_utc: datetime | None = None,
    ) -> ScheduledDrainReport:
        """Publish at most one highest-priority SCHEDULED post if daily quota & cooldown allow."""
        scheduled = await self.repository.list_scheduled_posts(limit=10)
        if not scheduled:
            return ScheduledDrainReport(checked=0, published=0, deferred=0)

        policy = self.profile.publishing
        stats = await self.repository.get_today_publish_stats(
            since_utc=self._today_start_utc(now_utc)
        )
        minutes_since_last = self._minutes_since_last(stats, now_utc)

        published_count = 0
        deferred_count = 0
        errors: list[str] = []
        media_ids: list[str] = []

        for post in scheduled:
            if published_count >= 1:
                deferred_count += 1
                continue

            category = await self.repository.get_post_category(post.id)
            meta = post.template_payload
            candidate = EditorialCandidate(
                cluster_id=str(post.cluster_id),
                category=category,
                urgency_score=int(meta.get("urgency_score", 6)),
                source_count=int(meta.get("source_count", 1)),
                has_real_media=bool(meta.get("has_real_media", True)),
                is_primary_district=True,
                has_neighborhood_match=bool(meta.get("neighborhood")),
                is_utility_exempt=(
                    post.template_type == TemplateType.PHARMACY_DUTY
                    or category == EventCategory.ECZANE
                ),
            )
            decision = evaluate_daily_quota(
                candidate,
                published_ai_today=stats.published_ai_today,
                category_counts_today=stats.category_counts_today,
                minutes_since_last_post=minutes_since_last,
                policy=policy,
            )
            if not decision.allowed:
                deferred_count += 1
                logger.info(
                    "publishing.scheduled_deferred",
                    post_id=str(post.id),
                    reason=decision.reason,
                )
                continue

            try:
                result = await self._publish_entity(post)
                published_count += 1
                media_ids.append(result.media_id)
                title = str(meta.get("title", "Planlı Gönderi"))
                mode_tag = " [DRY-RUN]" if result.dry_run else ""
                await self.reviewer.notify_status(
                    f"🚀 <b>Sıradaki Gönderi Yayınlandı{mode_tag}:</b> {title}\n"
                    f"🆔 Media ID: <code>{result.media_id}</code>"
                )
            except Exception as exc:
                errors.append(f"{post.id}: {exc}")
                logger.exception("publishing.scheduled_failed", post_id=str(post.id))

        return ScheduledDrainReport(
            checked=len(scheduled),
            published=published_count,
            deferred=deferred_count,
            errors=errors,
            published_media_ids=media_ids,
        )

    async def format_daily_status_summary(self, *, now_utc: datetime | None = None) -> str:
        """Build a concise Turkish status dashboard message for Telegram `/status`."""
        stats = await self.repository.get_today_publish_stats(
            since_utc=self._today_start_utc(now_utc)
        )
        queued = await self.repository.list_scheduled_posts(limit=20)
        policy = self.profile.publishing
        pharmacy_target = 1 if policy.include_daily_pharmacy else 0
        slots_str = ", ".join(policy.publish_slots)
        return (
            f"📊 <b>{self.profile.instagram_handle} — Günlük Yayın Durumu</b>\n\n"
            f"📰 AI Seçkin Haber Kotası: <b>{stats.published_ai_today}/"
            f"{policy.max_daily_ai_posts}</b>\n"
            f"💊 Sabit Nöbetçi Eczane: <b>{stats.published_pharmacy_today}/"
            f"{pharmacy_target}</b>\n"
            f"⏰ Onaylı Yayın Sırası: <b>{len(queued)} adet</b>\n"
            f"⏳ Soğuma Süresi: <b>{policy.min_gap_minutes} dk</b> | "
            f"🚨 Acil Override: <b>{policy.breaking_override_urgency}+/10</b>\n"
            f"🕐 Prime-Time Slotları: <code>{slots_str}</code>"
        )
