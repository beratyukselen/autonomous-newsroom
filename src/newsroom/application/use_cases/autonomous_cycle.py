"""24/7 Autonomous Editorial Slot Use Case bridging DB Clusters -> LangGraph -> Telegram/IG."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol
from uuid import UUID

import structlog

from newsroom.application.use_cases.editorial_pipeline import ProducePostFromClusterUseCase
from newsroom.application.use_cases.publishing import EditorialPublishingUseCase
from newsroom.core.config import TenantProfile
from newsroom.domain.entities import EventClusterEntity, RawArticleEntity
from newsroom.domain.enums import ApprovalStatus, ClusterStatus, EventCategory, TemplateType
from newsroom.domain.rules import (
    EditorialCandidate,
    compute_explore_score,
    infer_initial_urgency,
)

logger = structlog.get_logger(__name__)


class ClusterQueuePort(Protocol):
    """Persistence port for reading NEW event clusters and advancing their editorial status."""

    async def list_pending_clusters(
        self,
        *,
        lookback_hours: int = 24,
        limit: int = 15,
    ) -> list[tuple[EventClusterEntity, list[RawArticleEntity]]]:
        """Return recent NEW clusters with their linked raw articles."""
        ...

    async def update_cluster_editorial_state(
        self,
        cluster_id: UUID,
        *,
        status: ClusterStatus,
        urgency_score: int | None = None,
        category: EventCategory | None = None,
        neighborhood: str | None = None,
    ) -> None:
        """Persist refined editorial status and AI metadata for a cluster."""
        ...


@dataclass(frozen=True, slots=True)
class AutonomousSlotReport:
    """Execution telemetry for a single scheduled editorial production slot."""

    profile_id: str
    clusters_scanned: int
    posts_submitted: int
    posts_skipped: int
    submitted_post_ids: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def build_pharmacy_caption(
    profile: TenantProfile,
    *,
    date_label: str,
    pharmacy_count: int,
) -> str:
    """Build an engaging Turkish Instagram caption for the daily on-duty pharmacy card."""
    district = profile.region.primary_district
    city = profile.region.city
    return (
        f"💊 {date_label} — {city} {district} Nöbetçi Eczaneleri\n\n"
        f"{district} ilçemizde bugün nöbetçi olan {pharmacy_count} eczanenin güncel adres ve "
        "telefon bilgileri görselde yer almaktadır. 🏥\n\n"
        "Acil şifalar dileriz. İhtiyacı olabilecek sevdiklerinizle paylaşmayı ve kaydetmeyi "
        "unutmayın! 👇\n\n"
        "📰 Kaynak: Gaziantep Eczacı Odası\n\n"
        f"#{district.lower()} #{city.lower()} #nöbetçieczane "
        f"#{district.lower()}nöbetçieczane {profile.instagram_handle.replace('@', '#')}"
    )


def build_outage_caption(
    profile: TenantProfile,
    *,
    utility_kind: str,
    date_label: str,
    outage_count: int,
) -> str:
    """Build an engaging Turkish Instagram caption for active water/power outage alerts."""
    district = profile.region.primary_district
    city = profile.region.city
    is_water = utility_kind.upper() == "SU"
    emoji = "💧" if is_water else "⚡"
    kind_title = "Su Kesintisi (GASKİ)" if is_water else "Planlı Elektrik Kesintisi (Toroslar EDAŞ)"
    kind_source = "GASKİ" if is_water else "Toroslar EDAŞ"
    kind_tag = "#sukesintisi #gaski" if is_water else "#elektrikkesintisi #toroslaredaş"
    return (
        f"{emoji} {date_label} — {district} {kind_title} Uyarısı\n\n"
        f"{district} bölgesinde bugün {outage_count} farklı noktada kesinti bildirildi. "
        "Etkilenen mahalleler ve tahmini saatler görselde yer almaktadır.\n\n"
        "Etkilenen mahallelerdeki yakınlarınızı haberdar etmeyi unutmayın! 👇\n\n"
        f"📰 Kaynak: {kind_source}\n\n"
        f"#{district.lower()} #{city.lower()} {kind_tag} "
        f"{profile.instagram_handle.replace('@', '#')}"
    )


class RunEditorialSlotUseCase:
    """Selects the highest-Explore NEW cluster, runs 3-Agent LangGraph, and submits to Telegram."""

    def __init__(
        self,
        *,
        cluster_queue: ClusterQueuePort,
        producer: ProducePostFromClusterUseCase,
        publisher_workflow: EditorialPublishingUseCase,
    ) -> None:
        self.cluster_queue = cluster_queue
        self.producer = producer
        self.publisher_workflow = publisher_workflow

    def _pre_score_cluster(
        self,
        profile: TenantProfile,
        cluster: EventClusterEntity,
        articles: list[RawArticleEntity],
    ) -> float:
        has_media = any(bool(a.media_urls) for a in articles)
        body_sample = articles[0].content if articles else ""
        inferred_urgency = max(
            cluster.urgency_score,
            infer_initial_urgency(cluster.category, cluster.canonical_title, body_sample),
        )
        candidate = EditorialCandidate(
            cluster_id=str(cluster.id),
            category=cluster.category,
            urgency_score=inferred_urgency,
            source_count=max(1, len(articles)),
            has_real_media=has_media,
            is_primary_district=(
                cluster.district.lower() == profile.region.primary_district.lower()
            ),
            has_neighborhood_match=bool(cluster.neighborhood),
        )
        return compute_explore_score(candidate)

    async def execute(
        self,
        profile: TenantProfile,
        *,
        max_posts: int = 1,
        lookback_hours: int = 24,
        output_dir: Path = Path("output/generated"),
    ) -> AutonomousSlotReport:
        """Process ranked NEW clusters until `max_posts` editorial drafts are sent to Telegram."""
        pending = await self.cluster_queue.list_pending_clusters(
            lookback_hours=lookback_hours,
            limit=15,
        )
        if not pending:
            return AutonomousSlotReport(
                profile_id=profile.profile_id,
                clusters_scanned=0,
                posts_submitted=0,
                posts_skipped=0,
            )

        ranked = sorted(
            pending,
            key=lambda pair: self._pre_score_cluster(profile, pair[0], pair[1]),
            reverse=True,
        )

        submitted_ids: list[str] = []
        skipped_count = 0
        errors: list[str] = []

        for cluster, articles in ranked:
            if len(submitted_ids) >= max_posts:
                break

            try:
                pkg = await self.producer.execute(
                    profile=profile,
                    cluster=cluster,
                    source_articles=articles,
                    output_dir=output_dir,
                )
            except Exception as exc:
                errors.append(f"{cluster.id}: {exc}")
                logger.exception("autonomous_slot.cluster_failed", cluster_id=str(cluster.id))
                continue

            if not pkg.should_publish or pkg.classification is None or not pkg.rendered_paths:
                skipped_count += 1
                await self.cluster_queue.update_cluster_editorial_state(
                    cluster.id,
                    status=ClusterStatus.REJECTED,
                    urgency_score=pkg.classification.urgency_score if pkg.classification else None,
                    category=pkg.classification.category if pkg.classification else None,
                    neighborhood=(pkg.classification.neighborhood if pkg.classification else None),
                )
                continue

            cls = pkg.classification
            source_urls = [
                candidate_url
                for a in articles
                for candidate_url in (a.url or a.external_id,)
                if candidate_url and candidate_url.startswith(("http://", "https://"))
            ]
            has_real_media = any(bool(a.media_urls) for a in articles)
            template_payload: dict[str, object] = {
                "theme": cls.recommended_theme.value,
                "trace_id": pkg.trace_id,
            }
            if pkg.card_payload is not None:
                dumped = pkg.card_payload.model_dump(mode="json")
                template_payload["card_payload"] = dumped
                bg = dumped.get("background_image") or dumped.get("cover_image")
                if isinstance(bg, str) and bg:
                    template_payload["background_image"] = bg

            outcome = await self.publisher_workflow.submit_post(
                cluster_id=cluster.id,
                title=cluster.canonical_title,
                category=cls.category,
                template_type=pkg.card_payload.template_type
                if pkg.card_payload is not None
                else TemplateType.BREAKING_NEWS,
                rendered_paths=pkg.rendered_paths,
                caption=pkg.caption,
                district=cls.district,
                neighborhood=cls.neighborhood,
                urgency_score=cls.urgency_score,
                source_count=max(1, len(articles)),
                has_real_media=has_real_media,
                source_urls=source_urls,
                template_payload=template_payload,
            )

            next_status = (
                ClusterStatus.PUBLISHED
                if outcome.published_result is not None
                else (
                    ClusterStatus.REJECTED
                    if outcome.approval_status == ApprovalStatus.REJECTED
                    else ClusterStatus.PENDING_APPROVAL
                )
            )
            await self.cluster_queue.update_cluster_editorial_state(
                cluster.id,
                status=next_status,
                urgency_score=cls.urgency_score,
                category=cls.category,
                neighborhood=cls.neighborhood,
            )

            if outcome.approval_status == ApprovalStatus.REJECTED:
                skipped_count += 1
            else:
                submitted_ids.append(str(outcome.post_id))

        return AutonomousSlotReport(
            profile_id=profile.profile_id,
            clusters_scanned=len(ranked),
            posts_submitted=len(submitted_ids),
            posts_skipped=skipped_count,
            submitted_post_ids=submitted_ids,
            errors=errors,
        )
