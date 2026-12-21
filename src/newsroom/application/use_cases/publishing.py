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

from newsroom.application.dto.agent_outputs import (
    ArtDirectionPackage,
    _tr_upper,
    sanitize_card_payload_for_instagram,
)
from newsroom.application.dto.visual_cards import (
    BaseCardPayload,
    BreakingNewsCardPayload,
    ComparisonCardPayload,
    IconSummaryItem,
    MemorialCardPayload,
    PharmacyDutyPayload,
    QuoteVoicePayload,
    UtilityOutagePayload,
    ViralCarouselPayload,
)
from newsroom.core.config import TenantProfile
from newsroom.domain.content_safety import (
    evaluate_content_safety,
    sanitize_caption_for_instagram,
    sanitize_image_prompt_for_instagram,
)
from newsroom.domain.entities import GeneratedPostEntity
from newsroom.domain.enums import ApprovalStatus, EventCategory, TemplateType, VisualTheme
from newsroom.domain.interfaces.ai import ImageGeneratorPort, StructuredLLMClientPort
from newsroom.domain.interfaces.publishers import (
    DailyPublishStats,
    EditorialReviewPort,
    EditorialReviewRequest,
    InstagramPublisherPort,
    PostRepositoryPort,
    PublishedMediaResult,
)
from newsroom.domain.interfaces.renderer import CardRendererPort, StoryRendererPort
from newsroom.domain.rules import (
    EditorialCandidate,
    QuotaDecision,
    evaluate_daily_quota,
)
from newsroom.infrastructure.publishers.instagram import (
    DryRunInstagramPublisher,
    ensure_jpeg_asset,
    resolve_public_media_urls,
)
from newsroom.infrastructure.publishers.telegram_bot import EditorActionName

logger = structlog.get_logger(__name__)

RegenerateHook = Callable[[UUID], Awaitable[str]]
CdnSyncHook = Callable[[Sequence[Path]], Awaitable[Sequence[str]]]

_THEME_CYCLE: tuple[VisualTheme, ...] = (
    VisualTheme.CRIMSON_ALERT,
    VisualTheme.OCEAN_CIVIC,
    VisualTheme.EMERALD_GOOD,
    VisualTheme.AMBER_UTILITY,
)

_CARD_MODEL_BY_TEMPLATE: dict[TemplateType, type[BaseCardPayload]] = {
    TemplateType.BREAKING_NEWS: BreakingNewsCardPayload,
    TemplateType.VIRAL_CAROUSEL: ViralCarouselPayload,
    TemplateType.PHARMACY_DUTY: PharmacyDutyPayload,
    TemplateType.POWER_OUTAGE: UtilityOutagePayload,
    TemplateType.COMPARISON_CARD: ComparisonCardPayload,
    TemplateType.QUOTE_VOICE: QuoteVoicePayload,
    TemplateType.MEMORIAL_CARD: MemorialCardPayload,
}

_REGEN_ART_DIRECTOR_PROMPT = (
    "Sen @sahinbeysondakika Instagram sayfasının Baş Editörü ve Sanat Yönetmenisin. "
    "Aşağıdaki haber için ÖNCEKİNDEN FARKLI, daha vurucu yeni bir manşet, kısa alt başlık, "
    "3 ikonlu özet kutusu ve habere BİREBİR uygun, yazısız, sinematik İngilizce arka plan "
    "fotoğrafı üretim promptu (`image_generation_prompt`) üret. "
    "5N1K KURALI: Mevcut açıklamada geçen somut adres, mahalle, cadde, saat, kurum/işletme adı "
    "ve tarih bilgilerini özet kutularında ve slayt detaylarında mutlaka koru. "
    "`image_generation_prompt` mutlaka haberdeki somut olayı (ör. yangın/itfaiye müdahalesi, "
    "kar yağışı/kış sokağı, modern sosyal konut apartmanları, hastane acil girişi, trafik, "
    "futbol sahası vb.) Gaziantep/Türkiye atmosferinde 35mm haber fotoğrafçılığı tarzında "
    "İngilizce tarif etmeli ve 'photorealistic editorial photojournalism, natural lighting, "
    "no text, no words, no logos, no watermark' ifadesini içermelidir. "
    "summary_boxes içindeki icon alanı yalnızca şu listeden olabilir: pin, phone, clock, "
    "calendar, bolt, droplet, gavel, flame, hospital, user, family, bell, quote, road, info, "
    "trophy, check, star. "
    "INSTAGRAM İHLAL KORUMA DİLİ: Başlık ve kutularda ASLA uyuşturucu/esrar/eroin/cinayet/"
    "öldürüldü/ceset/bıçak/silah/tabanca/intihar kelimeleri veya yıldızlı sansür kullanma; "
    "'yasaklı madde', 'ağır olay', 'yaşamını yitirdi', 'kesici alet', 'ateşli olay' gibi nötr "
    "gazetecilik ifadeleri yaz. AI görsel promptunda ASLA kan, silah, bıçak, uyuşturucu veya "
    "şiddet sahnesi tarif etme."
)


def select_next_visual_theme(
    current_theme: VisualTheme | None,
    *,
    category: EventCategory,
    template_type: TemplateType,
) -> VisualTheme:
    """Select a visually distinct editorial theme while locking NOIR_MEMORIAL for condolences."""
    if category == EventCategory.VEFAT_TAZIYE or template_type == TemplateType.MEMORIAL_CARD:
        return VisualTheme.NOIR_MEMORIAL
    if current_theme in _THEME_CYCLE:
        idx = _THEME_CYCLE.index(current_theme)
        return _THEME_CYCLE[(idx + 1) % len(_THEME_CYCLE)]
    return VisualTheme.OCEAN_CIVIC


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
        renderer: CardRendererPort | None = None,
        story_renderer: StoryRendererPort | None = None,
        cdn_sync_hook: CdnSyncHook | None = None,
        llm_client: StructuredLLMClientPort | None = None,
        image_generator: ImageGeneratorPort | None = None,
        regen_output_dir: Path = Path("output/regenerated"),
    ) -> None:
        self.profile = profile
        self.repository = repository
        self.reviewer = reviewer
        self.publisher = publisher
        self.public_media_base_url = public_media_base_url
        self.regenerate_hook = regenerate_hook
        self.renderer = renderer
        self.story_renderer: StoryRendererPort | None = story_renderer or (
            renderer if hasattr(renderer, "render_story_reshare") else None  # type: ignore[assignment]
        )
        self.cdn_sync_hook = cdn_sync_hook
        self.llm_client = llm_client
        self.image_generator = image_generator
        self.regen_output_dir = regen_output_dir
        self.last_regenerated_post_id: UUID | None = None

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

    @staticmethod
    def _is_reel_post(post: GeneratedPostEntity) -> bool:
        meta = post.template_payload
        if str(meta.get("media_kind", "")).upper() == "REEL":
            return True
        video_raw = str(meta.get("video_path", "")).strip()
        return bool(video_raw) or post.rendered_image_path.lower().endswith(".mp4")

    @staticmethod
    def _extract_video_path(post: GeneratedPostEntity) -> str:
        video_raw = str(post.template_payload.get("video_path", "")).strip()
        if video_raw:
            return video_raw
        return post.rendered_image_path

    async def _publish_entity(self, post: GeneratedPostEntity) -> PublishedMediaResult:
        allow_fallback = isinstance(self.publisher, DryRunInstagramPublisher)
        # Final belt-and-suspenders Meta Content Safety Gate before hitting Instagram Graph API
        title_text = str(post.template_payload.get("title", ""))
        safety_check = evaluate_content_safety(f"{title_text}\n{post.caption}")
        if safety_check.is_blocked:
            msg = (
                f"Instagram hesap güvenliği nedeniyle yayın engellendi "
                f"({', '.join(safety_check.categories)}): {safety_check.reason}"
            )
            raise ValueError(msg)

        safe_caption = sanitize_caption_for_instagram(post.caption).text
        if self._is_reel_post(post):
            video_urls = resolve_public_media_urls(
                [self._extract_video_path(post)],
                self.public_media_base_url,
                allow_local_fallback=allow_fallback,
                convert_local_png_to_jpeg=False,
            )
            result = await self.publisher.publish_reel(video_urls[0], safe_caption)
        else:
            image_urls = resolve_public_media_urls(
                self._extract_image_paths(post),
                self.public_media_base_url,
                allow_local_fallback=allow_fallback,
                convert_local_png_to_jpeg=not allow_fallback,
            )
            result = await self.publisher.publish_post(image_urls, safe_caption)
        await self.repository.mark_published(
            post.id,
            instagram_media_id=result.media_id,
            published_at=result.published_at,
        )
        return result

    def _resolve_story_cover_source(self, post: GeneratedPostEntity) -> tuple[Path | str, int]:
        """Locate the best local (or fallback CDN) cover image path and slide count for Story."""
        cover_raw = str(post.template_payload.get("cover_image_path", "")).strip()
        if cover_raw:
            if cover_raw.startswith(("http://", "https://")):
                return cover_raw, 1
            cover_path = Path(cover_raw)
            if cover_path.exists():
                return cover_path, 1
            cover_local = self.regen_output_dir / cover_path.name
            if cover_local.exists():
                return cover_local, 1

        raw_paths = self._extract_image_paths(post)
        first_raw = raw_paths[0]
        if first_raw.startswith(("http://", "https://")):
            return first_raw, len(raw_paths)

        direct_path = Path(first_raw)
        if direct_path.exists():
            return direct_path, len(raw_paths)

        fallback_local = self.regen_output_dir / direct_path.name
        if fallback_local.exists():
            return fallback_local, len(raw_paths)

        fallback_urls = resolve_public_media_urls(
            [first_raw],
            self.public_media_base_url,
            allow_local_fallback=isinstance(self.publisher, DryRunInstagramPublisher),
        )
        return fallback_urls[0], len(raw_paths)

    async def _publish_story_for_entity(
        self,
        post: GeneratedPostEntity,
    ) -> PublishedMediaResult:
        """Render a 1080x1920 reshare Story JPEG, sync to CDN if configured, and publish."""
        cover_src, slide_count = self._resolve_story_cover_source(post)
        meta = dict(post.template_payload)
        stored_card = meta.get("card_payload")
        location_badge: str | None = None
        if isinstance(stored_card, dict) and stored_card.get("location_badge"):
            location_badge = str(stored_card["location_badge"])
        else:
            district = str(meta.get("district", self.profile.region.primary_district))
            neighborhood_raw = meta.get("neighborhood")
            location_badge = (
                f"{_tr_upper(district)} / {_tr_upper(str(neighborhood_raw))}"
                if neighborhood_raw
                else f"GAZİANTEP / {_tr_upper(district)}"
            )

        story_asset: Path | str
        if self.story_renderer is not None:
            stem = (
                cover_src.stem
                if isinstance(cover_src, Path)
                else f"{self.profile.profile_id}_{str(post.id)[:8]}"
            )
            story_png = self.regen_output_dir / f"{stem}_story.png"
            cta_primary: str | None = None
            cta_secondary: str | None = None
            footer_chip: str | None = None
            if post.template_type == TemplateType.PHARMACY_DUTY:
                cta_primary = "NÖBETÇİ ECZANELER"
                cta_secondary = "KAYDET & PAYLAŞ"
                footer_chip = "NÖBETÇİ ECZANE"
            elif post.template_type == TemplateType.POWER_OUTAGE:
                cta_primary = "KESİNTİ DUYURUSU"
                cta_secondary = "DETAYLAR PROFİLDE"
                footer_chip = "KESİNTİ BİLGİSİ"
            elif self._is_reel_post(post):
                cta_primary = "YENİ REELS • 10 SORUDA TEST"
                cta_secondary = "PROFİLDEN İZLE"
                footer_chip = "GAZİANTEP QUİZ"

            rendered_png = await self.story_renderer.render_story_reshare(
                post_image=cover_src,
                output_path=story_png,
                instagram_handle=self.profile.instagram_handle,
                brand_name=_tr_upper(self.profile.display_name),
                location_badge=location_badge,
                slide_count=slide_count,
                cta_primary=cta_primary,
                cta_secondary=cta_secondary,
                footer_chip=footer_chip,
            )
            story_jpg = ensure_jpeg_asset(rendered_png)
            if (
                rendered_png.suffix.lower() == ".png"
                and story_jpg != rendered_png
                and story_jpg.exists()
            ):
                rendered_png.unlink(missing_ok=True)
            if self.cdn_sync_hook is not None:
                await self.cdn_sync_hook([story_jpg])
            story_asset = story_jpg
        else:
            story_asset = cover_src

        allow_fallback = isinstance(self.publisher, DryRunInstagramPublisher)
        story_urls = resolve_public_media_urls(
            [story_asset],
            self.public_media_base_url,
            allow_local_fallback=allow_fallback,
            convert_local_png_to_jpeg=not allow_fallback,
        )
        story_res = await self.publisher.publish_story(story_urls[0])

        meta["story_media_id"] = story_res.media_id
        meta["story_published_at"] = story_res.published_at.isoformat()
        if isinstance(story_asset, Path):
            meta["story_image_path"] = str(story_asset)
        await self.repository.update_rendered_media(
            post.id,
            rendered_image_path=post.rendered_image_path,
            template_type=post.template_type,
            template_payload=meta,
        )
        return story_res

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
        video_path: Path | None = None,
        review_notes: str | None = None,
    ) -> SubmissionOutcome:
        """Persist a rendered post, evaluate daily quota, and auto-publish or send to Telegram."""
        paths = [Path(p) for p in rendered_paths]
        if not paths and video_path is not None:
            paths = [video_path]
        if not paths:
            msg = "submit_post requires at least one rendered PNG/JPEG or video path."
            raise ValueError(msg)

        policy = self.profile.publishing
        resolved_district = district or self.profile.region.primary_district
        is_utility_exempt = (
            template_type in {TemplateType.PHARMACY_DUTY, TemplateType.POWER_OUTAGE}
            or category == EventCategory.ECZANE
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
        if video_path is not None:
            payload_meta["media_kind"] = "REEL"
            payload_meta["video_path"] = str(video_path)
            if paths[0] != video_path:
                payload_meta.setdefault("cover_image_path", str(paths[0]))

        entity = GeneratedPostEntity(
            cluster_id=cluster_id,
            template_type=template_type,
            template_payload=payload_meta,
            rendered_image_path=str(paths[0]),
            caption=caption,
            approval_status=initial_status,
        )
        saved = await self.repository.create_post(entity, category=category)

        # Path 1: Deterministic routine templates (PHARMACY_DUTY, POWER_OUTAGE) auto-publish
        if auto_approve and decision.allowed:
            published_res = await self._publish_entity(saved)
            mode_tag = " [DRY-RUN]" if published_res.dry_run else ""
            icon = (
                "💊"
                if template_type == TemplateType.PHARMACY_DUTY or category == EventCategory.ECZANE
                else "💧"
                if category == EventCategory.SU_KESINTISI
                else "⚡"
                if template_type == TemplateType.POWER_OUTAGE or category == EventCategory.ELEKTRIK
                else "🚀"
            )
            link_line = f"\n🔗 {published_res.permalink}" if published_res.permalink else ""
            await self.reviewer.notify_status(
                f"{icon} <b>Otomatik Yayınlandı{mode_tag}:</b> {html.escape(title)}\n"
                f"🆔 Media ID: <code>{published_res.media_id}</code>{link_line}"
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
            video_path=video_path,
            review_notes=review_notes,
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
            edit_safety = evaluate_content_safety(cleaned_caption)
            if edit_safety.is_blocked:
                terms = ", ".join(edit_safety.matched_terms) or "yasaklı ifade"
                return (
                    "🛡️ <b>Instagram Hesap Koruması — Açıklama Kaydedilmedi!</b>\n"
                    f"Metinde sıfır tolerans kapsamındaki ifade tespit edildi "
                    f"(<code>{html.escape(terms)}</code>). Hesabının ihlal yememesi için "
                    "bu ifadeyi çıkarıp tekrar gönderebilirsin."
                )
            sanitized_edit = sanitize_caption_for_instagram(cleaned_caption)
            await self.repository.update_caption(post_id, sanitized_edit.text)
            safety_note = (
                "\n\n🛡️ <i>Meta uyumu için otomatik düzeltildi: "
                f"{html.escape(', '.join(sanitized_edit.replacements[:5]))}</i>"
                if sanitized_edit.was_modified
                else ""
            )
            return (
                "✏️ <b>Açıklama güncellendi (Tam Metin):</b>\n\n"
                f"<i>{html.escape(sanitized_edit.text)}</i>{safety_note}\n\n"
                "Aşağıdaki butonlardan hemen paylaşabilir veya sıraya ekleyebilirsin."
            )

        if action == "regen":
            # Allow regenerating even after publishing (e.g. if the editor deleted an IG post and
            # wants a fresh visual). Each regen spawns a new independent draft post_id so the new
            # card can always be published cleanly without colliding with the earlier Media ID.
            if self.regenerate_hook is not None:
                return await self.regenerate_hook(post_id)
            if self._is_reel_post(post):
                return (
                    "🎬 <b>Reels videoları için yeni soru seti ve video üretmek istersen</b> "
                    "sohbete <code>/quiz</code> (veya <code>/quiz şive</code>, "
                    "<code>/quiz yemek</code>, <code>/quiz şahinbey</code>, "
                    "<code>/quiz tarih</code>, <code>/quiz spor</code>) yazabilirsin!"
                )
            if self.renderer is not None:
                return await self._regenerate_visual_variation(post)
            await self.repository.update_approval_status(post_id, ApprovalStatus.PENDING)
            return "🎨 Görsel/metin yenileme isteği sıraya alındı."

        if action == "publish":
            if post.instagram_media_id:
                return (
                    f"ℹ️ Bu gönderi zaten yayınlanmış (Media ID: "
                    f"<code>{post.instagram_media_id}</code>).\n"
                    "Instagram'dan silip yeni bir görselle tekrar paylaşmak istiyorsan önce "
                    "<b>🎨 Görseli Yenile</b> butonuna basıp yeni gelen karttan paylaşabilirsin."
                )
            pub_safety = evaluate_content_safety(
                f"{post.template_payload.get('title', '')}\n{post.caption}"
            )
            if pub_safety.is_blocked:
                terms = ", ".join(pub_safety.matched_terms) or "sıfır tolerans içerik"
                return (
                    "🛡️ <b>Instagram Hesap Koruması — Yayın Durduruldu!</b>\n"
                    f"Bu taslakta Instagram hesap kapatma riski taşıyan ifade bulundu "
                    f"(<code>{html.escape(terms)}</code>).\n"
                    "<i>Hesabını korumak için bu gönderiyi ❌ Reddet ile kapatmanı öneririm.</i>"
                )
            published = await self._publish_entity(post)
            mode_tag = " (DRY-RUN)" if published.dry_run else ""
            link_line = f"\n🔗 {published.permalink}" if published.permalink else ""
            return (
                f"✅ <b>Instagram'da Yayınlandı{mode_tag}!</b>\n"
                f"🆔 Media ID: <code>{published.media_id}</code>{link_line}"
            )

        if action == "publish_story":
            existing_feed_id = post.instagram_media_id
            existing_story_id = post.template_payload.get("story_media_id")
            if existing_feed_id and existing_story_id:
                return (
                    f"ℹ️ Bu gönderi hem akışta (<code>{existing_feed_id}</code>) "
                    f"hem hikayede (<code>{existing_story_id}</code>) zaten paylaşılmış."
                )

            if not existing_feed_id:
                ps_safety = evaluate_content_safety(
                    f"{post.template_payload.get('title', '')}\n{post.caption}"
                )
                if ps_safety.is_blocked:
                    terms = ", ".join(ps_safety.matched_terms) or "sıfır tolerans içerik"
                    return (
                        "🛡️ <b>Instagram Hesap Koruması — Yayın Durduruldu!</b>\n"
                        f"Bu taslakta Instagram hesap kapatma riski taşıyan ifade bulundu "
                        f"(<code>{html.escape(terms)}</code>).\n"
                        "<i>Hesabını korumak için bu gönderiyi ❌ Reddet ile "
                        "kapatmanı öneririm.</i>"
                    )

            feed_result: PublishedMediaResult | None = None
            if not existing_feed_id:
                feed_result = await self._publish_entity(post)
                refreshed = await self.repository.get_post(post.id)
                if refreshed is not None:
                    post = refreshed

            try:
                story_result = await self._publish_story_for_entity(post)
            except Exception as exc:
                if feed_result is not None:
                    logger.exception("publishing.story_failed_after_feed", post_id=str(post.id))
                    mode_tag = " (DRY-RUN)" if feed_result.dry_run else ""
                    link_line = f"\n🔗 {feed_result.permalink}" if feed_result.permalink else ""
                    return (
                        f"✅ <b>Instagram Gönderisi Yayınlandı{mode_tag}!</b>\n"
                        f"🆔 Gönderi ID: <code>{feed_result.media_id}</code>{link_line}\n\n"
                        f"⚠️ <b>Hikaye paylaşımı başarısız oldu:</b> "
                        f"<code>{html.escape(str(exc)[:260])}</code>\n"
                        "<i>Aynı karttan tekrar <b>📲 Paylaş + Hikaye</b> butonuna basarak "
                        "yalnızca hikayeyi yeniden deneyebilirsin.</i>"
                    )
                raise

            mode_tag = " (DRY-RUN)" if story_result.dry_run else ""
            if feed_result is not None:
                link_line = f"\n🔗 {feed_result.permalink}" if feed_result.permalink else ""
                return (
                    f"✅ <b>Instagram Gönderi + Hikaye Yayınlandı{mode_tag}!</b>\n"
                    f"🆔 Gönderi ID: <code>{feed_result.media_id}</code>{link_line}\n"
                    f"📲 Hikaye ID: <code>{story_result.media_id}</code>"
                )
            return (
                f"📲 <b>Instagram Hikayesi Yayınlandı{mode_tag}!</b>\n"
                f"🆔 Hikaye ID: <code>{story_result.media_id}</code>\n"
                f"<i>(Gönderi zaten akışta yayındaydı: <code>{existing_feed_id}</code>)</i>"
            )

        return f"⚠️ Bilinmeyen işlem: {action}"

    async def _regenerate_visual_variation(self, post: GeneratedPostEntity) -> str:
        """Render a fresh theme/layout variation for an existing draft and resend to Telegram."""
        assert self.renderer is not None
        meta = dict(post.template_payload)
        attempt = int(meta.get("regen_attempt", 0)) + 1
        category = await self.repository.get_post_category(post.id)

        raw_theme = meta.get("theme")
        current_theme: VisualTheme | None = None
        if isinstance(raw_theme, str):
            try:
                current_theme = VisualTheme(raw_theme)
            except ValueError:
                current_theme = None

        next_theme = select_next_visual_theme(
            current_theme,
            category=category,
            template_type=post.template_type,
        )
        title = str(meta.get("title", "Şahinbey Son Dakika"))
        district = str(meta.get("district", self.profile.region.primary_district))
        neighborhood_raw = meta.get("neighborhood")
        neighborhood = str(neighborhood_raw) if neighborhood_raw else None
        location_badge = (
            f"{_tr_upper(district)} / {_tr_upper(neighborhood)}"
            if neighborhood
            else f"GAZİANTEP / {_tr_upper(district)}"
        )

        # Optionally generate fresh headline + bespoke AI scene prompt via LLM first
        is_memorial = (
            category == EventCategory.VEFAT_TAZIYE
            or post.template_type == TemplateType.MEMORIAL_CARD
        )
        is_editorial_news = post.template_type in {
            TemplateType.BREAKING_NEWS,
            TemplateType.VIRAL_CAROUSEL,
            TemplateType.QUOTE_VOICE,
        }
        art: ArtDirectionPackage | None = None
        if is_editorial_news and self.llm_client is not None:
            try:
                llm_res = await self.llm_client.generate_structured(
                    system_prompt=_REGEN_ART_DIRECTOR_PROMPT,
                    user_prompt=(
                        f"BASLIK: {title}\n"
                        f"KATEGORI: {category.value}\n"
                        f"ILCE_MAHALLE: {location_badge}\n"
                        f"VARYASYON_NO: {attempt}\n"
                        f"MEVCUT_ACIKLAMA: {post.caption[:650]}"
                    ),
                    response_model=ArtDirectionPackage,
                )
                art = llm_res.parsed
            except Exception as exc:
                logger.warning(
                    "publishing.regen_llm_fallback", post_id=str(post.id), error=str(exc)
                )

        stored_card = meta.get("card_payload")
        background_image = str(meta.get("background_image", "")).strip()
        if not background_image and isinstance(stored_card, dict):
            background_image = str(
                stored_card.get("background_image") or stored_card.get("cover_image") or ""
            ).strip()

        # Whenever the editor taps 🎨 Görseli Yenile on an editorial news post, ALWAYS generate a
        # brand-new bespoke AI photograph matched to this exact news story (even if the previous
        # draft already had a local or external image) so broken/off-topic photos are replaced.
        should_generate_fresh_ai_bg = is_editorial_news and not is_memorial
        if should_generate_fresh_ai_bg and self.image_generator is not None:
            bg_path = (
                self.regen_output_dir / "backgrounds" / f"bg_{str(post.id)[:8]}_v{attempt}.jpg"
            )
            ai_scene = (
                art.image_generation_prompt.strip()
                if art is not None and art.image_generation_prompt
                else ""
            )
            if not ai_scene:
                summary_snippet = post.caption.split("\n\n")[0].strip()[:200]
                ai_scene = (
                    f"Photorealistic 35mm documentary news photograph depicting the scene of: "
                    f"{title}. Context: {summary_snippet}. Setting in Gaziantep Turkey, "
                    f"cinematic natural newsroom lighting, variation angle {attempt}, "
                    f"no text, no words, no logos, no watermark."
                )
            safe_ai_scene = sanitize_image_prompt_for_instagram(ai_scene) or ai_scene
            safe_title_part = (
                f" | {title}" if sanitize_image_prompt_for_instagram(title) == title else ""
            )
            unique_seed = int(datetime.now(UTC).timestamp()) % 1_000_000 + attempt * 9_973
            generated_bg = await self.image_generator.generate_background(
                f"[CATEGORY:{category.value}] [VARIANT:{attempt}] [SEED:{unique_seed}] "
                f"{safe_ai_scene}{safe_title_part}",
                bg_path,
            )
            background_image = str(generated_bg)

        # Build refreshed card DTO: prefer freshly generated LLM art direction, otherwise update
        # stored card_payload (CRITICAL: inject the newly generated `background_image` too!)
        card_payload: BaseCardPayload | None = None
        if art is not None:
            use_carousel = attempt % 2 == 0 and not is_memorial
            if use_carousel:
                card_payload = ViralCarouselPayload(
                    theme=next_theme,
                    brand_name=_tr_upper(self.profile.display_name),
                    instagram_handle=self.profile.instagram_handle,
                    location_badge=location_badge,
                    cover_image=background_image or post.rendered_image_path,
                    hook_headline=f"{art.headline_white} {art.headline_accent}".strip(),
                    hook_subheadline=art.kicker,
                    detail_lead=art.subheadline,
                    detail_paragraphs=art.detail_paragraphs or [art.subheadline],
                )
            else:
                card_payload = BreakingNewsCardPayload(
                    theme=next_theme,
                    brand_name=_tr_upper(self.profile.display_name),
                    instagram_handle=self.profile.instagram_handle,
                    location_badge=location_badge,
                    kicker=art.kicker,
                    headline_white=art.headline_white,
                    headline_accent=art.headline_accent,
                    subheadline=art.subheadline,
                    background_image=background_image or post.rendered_image_path,
                    summary_items=art.summary_boxes,
                )
        elif isinstance(stored_card, dict):
            model_cls = _CARD_MODEL_BY_TEMPLATE.get(post.template_type)
            if model_cls is not None:
                try:
                    updated_dict = dict(stored_card)
                    updated_dict["theme"] = next_theme.value
                    if background_image:
                        if "background_image" in updated_dict:
                            updated_dict["background_image"] = background_image
                        if "cover_image" in updated_dict:
                            updated_dict["cover_image"] = background_image
                    card_payload = model_cls.model_validate(updated_dict)
                except Exception:
                    card_payload = None

        if card_payload is None:
            words = title.split()
            split_at = max(1, len(words) // 2)
            hl_white = _tr_upper(" ".join(words[:split_at]))[:56]
            hl_accent = _tr_upper(" ".join(words[split_at:]) or "SON DAKİKA")[:56]
            raw_paras = [
                p.strip()
                for p in post.caption.split("\n\n")
                if p.strip() and not p.strip().startswith("#") and not p.strip().startswith("📰")
            ]
            first_para = (raw_paras[0] if raw_paras else title)[:220]
            body_paras = [p[:240] for p in raw_paras[1:4]] or [first_para]
            if attempt % 2 == 0 and category != EventCategory.VEFAT_TAZIYE:
                card_payload = ViralCarouselPayload(
                    theme=next_theme,
                    brand_name=_tr_upper(self.profile.display_name),
                    instagram_handle=self.profile.instagram_handle,
                    location_badge=location_badge,
                    cover_image=background_image or post.rendered_image_path,
                    hook_headline=_tr_upper(title)[:90],
                    hook_subheadline="ŞAHİNBEY GÜNDEM",
                    detail_lead=first_para,
                    detail_paragraphs=body_paras,
                )
            else:
                card_payload = BreakingNewsCardPayload(
                    theme=next_theme,
                    brand_name=_tr_upper(self.profile.display_name),
                    instagram_handle=self.profile.instagram_handle,
                    location_badge=location_badge,
                    kicker="SON DAKİKA",
                    headline_white=hl_white,
                    headline_accent=hl_accent,
                    subheadline=first_para,
                    background_image=background_image or post.rendered_image_path,
                    summary_items=[
                        IconSummaryItem(
                            icon="pin",
                            highlight_title=neighborhood or district,
                            body_text="Gaziantep yerel kaynaklarından doğrulandı.",
                        ),
                        IconSummaryItem(
                            icon="star",
                            highlight_title=f"Tasarım v{attempt}",
                            body_text="Editör isteğiyle yeni görsel varyasyonu üretildi.",
                        ),
                        IconSummaryItem(
                            icon="info",
                            highlight_title="Detaylar",
                            body_text="Gelişmeler anlık olarak takip ediliyor.",
                        ),
                    ],
                )

        card_payload, _ = sanitize_card_payload_for_instagram(card_payload)
        safe_regen_caption = sanitize_caption_for_instagram(post.caption).text
        prefix = f"{self.profile.profile_id}_{str(post.id)[:8]}_v{attempt}"
        new_paths = await self.renderer.render_card(
            payload=card_payload,
            output_dir=self.regen_output_dir,
            filename_prefix=prefix,
        )
        meta["regen_attempt"] = attempt
        meta["parent_post_id"] = str(post.id)
        meta["theme"] = card_payload.theme.value
        meta["rendered_paths"] = [str(p) for p in new_paths]
        meta["card_payload"] = card_payload.model_dump(mode="json")
        if background_image:
            meta["background_image"] = background_image

        # Persist as a brand-new independent draft entity (`instagram_media_id=None`) so:
        # 1) Previous card buttons remain bound to their exact images (immutable versioning).
        # 2) Even if the editor published & deleted an earlier version on Instagram, the new
        #    regenerated card can be published cleanly without hitting the duplicate-publish lock.
        variant_entity = GeneratedPostEntity(
            cluster_id=post.cluster_id,
            template_type=card_payload.template_type,
            template_payload=meta,
            rendered_image_path=str(new_paths[0]),
            caption=safe_regen_caption,
            approval_status=ApprovalStatus.PENDING,
            instagram_media_id=None,
            published_at=None,
        )
        saved_variant = await self.repository.create_post(variant_entity, category=category)
        self.last_regenerated_post_id = saved_variant.id

        source_urls_raw = meta.get("source_urls")
        source_urls = [str(u) for u in source_urls_raw] if isinstance(source_urls_raw, list) else []
        review_req = EditorialReviewRequest(
            post_id=saved_variant.id,
            title=f"{title} (v{attempt})",
            category=category,
            district=district,
            neighborhood=neighborhood,
            urgency_score=int(meta.get("urgency_score", 6)),
            explore_score=float(meta.get("explore_score", 60.0)),
            template_type=card_payload.template_type,
            image_paths=new_paths,
            caption=safe_regen_caption,
            source_urls=source_urls,
        )
        await self.reviewer.send_for_approval(review_req)
        return (
            f"🎨 <b>Yeni görsel üretildi (v{attempt})!</b>\n"
            f"Şablon: <code>{card_payload.template_type.value}</code> | "
            f"Tema: <code>{card_payload.theme.value}</code>\n"
            "Yeni taslak bağımsız olarak yukarıda 5 butonla onaya sunuldu."
        )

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
                    post.template_type in {TemplateType.PHARMACY_DUTY, TemplateType.POWER_OUTAGE}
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
                link_line = f"\n🔗 {result.permalink}" if result.permalink else ""
                await self.reviewer.notify_status(
                    f"🚀 <b>Sıradaki Gönderi Yayınlandı{mode_tag}:</b> {html.escape(title)}\n"
                    f"🆔 Media ID: <code>{result.media_id}</code>{link_line}"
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
