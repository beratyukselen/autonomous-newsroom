"""Unit tests for the 24/7 Autonomous Editorial Slot runner and daily utility captions."""

from pathlib import Path
from uuid import UUID, uuid4

from newsroom.application.dto.visual_cards import BaseCardPayload
from newsroom.application.use_cases.autonomous_cycle import (
    RunEditorialSlotUseCase,
    build_outage_caption,
    build_pharmacy_caption,
)
from newsroom.application.use_cases.editorial_pipeline import ProducePostFromClusterUseCase
from newsroom.application.use_cases.publishing import EditorialPublishingUseCase
from newsroom.core.config import Settings
from newsroom.domain.entities import EventClusterEntity, RawArticleEntity
from newsroom.domain.enums import ClusterStatus, EventCategory
from newsroom.infrastructure.ai import (
    DeterministicMockLLMClient,
    LangfuseHttpTracer,
    NewsroomMultiAgentGraph,
)
from newsroom.infrastructure.db import InMemoryPostRepository
from newsroom.infrastructure.publishers import (
    DryRunInstagramPublisher,
    DryRunTelegramNotifier,
)
from newsroom.infrastructure.vision import LocalAtmosphericBackgroundGenerator


class _InMemoryClusterQueue:
    def __init__(
        self,
        items: list[tuple[EventClusterEntity, list[RawArticleEntity]]],
    ) -> None:
        self.items = items
        self.status_updates: dict[UUID, ClusterStatus] = {}

    async def list_pending_clusters(
        self,
        *,
        lookback_hours: int = 24,
        limit: int = 15,
    ) -> list[tuple[EventClusterEntity, list[RawArticleEntity]]]:
        return self.items[:limit]

    async def update_cluster_editorial_state(
        self,
        cluster_id: UUID,
        *,
        status: ClusterStatus,
        urgency_score: int | None = None,
        category: EventCategory | None = None,
        neighborhood: str | None = None,
    ) -> None:
        self.status_updates[cluster_id] = status


class _FastStubRenderer:
    async def render_card(
        self,
        payload: BaseCardPayload,
        output_dir: Path,
        filename_prefix: str,
    ) -> list[Path]:
        output_dir.mkdir(parents=True, exist_ok=True)
        out = output_dir / f"{filename_prefix}.png"
        out.write_bytes(b"PNG_STUB")
        return [out]


def test_daily_utility_caption_builders() -> None:
    profile = Settings(active_profile="sahinbey").load_tenant_profile()
    pharm = build_pharmacy_caption(profile, date_label="1 Aralık 2026", pharmacy_count=8)
    assert "8 eczanenin" in pharm
    assert "#sahinbeysondakika" in pharm

    water = build_outage_caption(
        profile, utility_kind="SU", date_label="1 Aralık 2026", outage_count=3
    )
    assert "GASKİ" in water and "#gaski" in water

    power = build_outage_caption(
        profile, utility_kind="ELEKTRIK", date_label="1 Aralık 2026", outage_count=4
    )
    assert "Toroslar EDAŞ" in power and "#elektrikkesintisi" in power


async def test_autonomous_editorial_slot_picks_highest_explore_cluster_and_submits(
    tmp_path: Path,
) -> None:
    profile = Settings(active_profile="sahinbey").load_tenant_profile()
    low_cluster = EventClusterEntity(
        canonical_title="Gaziantep'te rutin toplantı yapıldı",
        category=EventCategory.BELEDIYE,
        district="Şehitkamil",
        urgency_score=5,
    )
    low_articles = [
        RawArticleEntity(
            source_id=uuid4(),
            external_id="https://example.com/low",
            title=low_cluster.canonical_title,
            content="Rutin toplantı gerçekleştirildi.",
            media_urls=[],
        )
    ]

    high_cluster = EventClusterEntity(
        canonical_title="Şahinbey Karataş'ta büyük depo yangını kontrol altına alındı",
        category=EventCategory.ASAYIS,
        district="Şahinbey",
        neighborhood="Karataş",
        urgency_score=8,
    )
    high_articles = [
        RawArticleEntity(
            source_id=uuid4(),
            external_id="https://gaziantep27.net/yangin-1",
            title=high_cluster.canonical_title,
            content="Karataş Mahallesi'ndeki depoda çıkan yangına 12 itfaiye aracı müdahale etti.",
            media_urls=["https://gaziantep27.net/img/yangin.jpg"],
        ),
        RawArticleEntity(
            source_id=uuid4(),
            external_id="https://telgraf.net/yangin-2",
            title="Karataş'taki yangın söndürüldü",
            content="Şahinbey itfaiye ekipleri yangını kısa sürede kontrol altına aldı.",
            media_urls=[],
        ),
    ]

    cluster_queue = _InMemoryClusterQueue(
        [(low_cluster, low_articles), (high_cluster, high_articles)]
    )
    post_repo = InMemoryPostRepository()
    reviewer = DryRunTelegramNotifier()
    publisher = DryRunInstagramPublisher()
    renderer = _FastStubRenderer()
    llm_client = DeterministicMockLLMClient()
    image_gen = LocalAtmosphericBackgroundGenerator(width=320, height=240)

    graph = NewsroomMultiAgentGraph(
        llm_client=llm_client,
        image_generator=image_gen,
        tracer=LangfuseHttpTracer(),
    )
    producer = ProducePostFromClusterUseCase(graph=graph, renderer=renderer)
    pub_workflow = EditorialPublishingUseCase(
        profile=profile,
        repository=post_repo,
        reviewer=reviewer,
        publisher=publisher,
        renderer=renderer,
        llm_client=llm_client,
        image_generator=image_gen,
    )
    slot_uc = RunEditorialSlotUseCase(
        cluster_queue=cluster_queue,
        producer=producer,
        publisher_workflow=pub_workflow,
    )

    report = await slot_uc.execute(profile, max_posts=1, output_dir=tmp_path / "gen")

    assert report.clusters_scanned == 2
    assert report.posts_submitted == 1
    assert report.errors == []
    assert len(reviewer.sent_requests) == 1
    # Must have picked the higher-Explore Karataş multi-source cluster first!
    assert "Karataş" in reviewer.sent_requests[0].title
    assert cluster_queue.status_updates[high_cluster.id] == ClusterStatus.PENDING_APPROVAL
    # Stored serialized card_payload so Telegram `🎨 Görseli Yenile` works seamlessly
    saved_post = await post_repo.get_post(UUID(report.submitted_post_ids[0]))
    assert saved_post is not None
    assert "card_payload" in saved_post.template_payload
