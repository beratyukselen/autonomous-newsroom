"""Unit and end-to-end mock tests for the LangGraph Multi-Agent Newsroom workflow."""

from pathlib import Path
from uuid import uuid4

from newsroom.application.dto import (
    BaseCardPayload,
    BreakingNewsCardPayload,
    MemorialCardPayload,
    ViralCarouselPayload,
)
from newsroom.application.use_cases import ProducePostFromClusterUseCase
from newsroom.core.config import Settings
from newsroom.domain.entities import EventClusterEntity, RawArticleEntity
from newsroom.domain.enums import EventCategory, VisualTheme
from newsroom.infrastructure.ai import (
    DeterministicMockLLMClient,
    LangfuseHttpTracer,
    NewsroomMultiAgentGraph,
)
from newsroom.infrastructure.vision import LocalAtmosphericBackgroundGenerator


class _StubCardRenderer:
    def __init__(self) -> None:
        self.payloads: list[BaseCardPayload] = []

    async def render_card(
        self,
        payload: BaseCardPayload,
        output_dir: Path,
        filename_prefix: str,
    ) -> list[Path]:
        self.payloads.append(payload)
        return [output_dir / f"{filename_prefix}.png"]


def _build_graph() -> tuple[NewsroomMultiAgentGraph, LangfuseHttpTracer]:
    tracer = LangfuseHttpTracer()
    graph = NewsroomMultiAgentGraph(
        llm_client=DeterministicMockLLMClient(),
        image_generator=LocalAtmosphericBackgroundGenerator(),
        tracer=tracer,
    )
    return graph, tracer


async def test_graph_uses_real_photo_and_skips_genai_node(tmp_path: Path) -> None:
    profile = Settings(active_profile="sahinbey").load_tenant_profile()
    graph, tracer = _build_graph()
    renderer = _StubCardRenderer()
    uc = ProducePostFromClusterUseCase(graph=graph, renderer=renderer)

    cluster = EventClusterEntity(
        canonical_title="Karataş Mahallesi'nde fabrika yangını kontrol altına alındı",
        category=EventCategory.ASAYIS,
        district="Şahinbey",
        neighborhood="Karataş",
    )
    articles = [
        RawArticleEntity(
            source_id=uuid4(),
            external_id="a1",
            title=cluster.canonical_title,
            content="Gaziantep itfaiye ekipleri 12 araçla yangına müdahale etti.",
            media_urls=["https://cdn.example.com/yangin.jpg"],
        ),
        RawArticleEntity(
            source_id=uuid4(),
            external_id="a2",
            title="Karataş'ta depo yangını söndürüldü",
            content="Soğutma çalışmaları sürüyor, can kaybı yaşanmadı.",
            media_urls=[],
        ),
    ]

    pkg = await uc.execute(profile, cluster, articles, output_dir=tmp_path)

    assert pkg.should_publish is True
    assert pkg.executed_nodes == ["fact_checker", "geo_classifier", "art_director"]
    assert isinstance(pkg.card_payload, BreakingNewsCardPayload)
    assert pkg.card_payload.background_image == "https://cdn.example.com/yangin.jpg"
    assert len(tracer.recorded_spans) == 3
    assert "#karataş" in pkg.caption


async def test_graph_triggers_genai_background_and_viral_carousel_when_no_photo(
    tmp_path: Path,
) -> None:
    profile = Settings(active_profile="sahinbey").load_tenant_profile()
    graph, _ = _build_graph()
    renderer = _StubCardRenderer()
    uc = ProducePostFromClusterUseCase(graph=graph, renderer=renderer)

    cluster = EventClusterEntity(
        canonical_title="Şahintepe Mahallesi'nde gece yarısı silahlı gözaltı",
        category=EventCategory.ASAYIS,
        district="Şahinbey",
        neighborhood="Şahintepe",
    )
    articles = [
        RawArticleEntity(
            source_id=uuid4(),
            external_id="crime-1",
            title=cluster.canonical_title,
            content="Polis ekipleri ihbar üzerine bölgeye sevk edildi, 2 şüpheli gözaltında.",
            media_urls=[],
        )
    ]

    pkg = await uc.execute(profile, cluster, articles, output_dir=tmp_path)

    assert pkg.should_publish is True
    assert pkg.executed_nodes == [
        "fact_checker",
        "geo_classifier",
        "art_director",
        "genai_background",
    ]
    assert isinstance(pkg.card_payload, ViralCarouselPayload)
    assert Path(pkg.card_payload.cover_image).exists()


async def test_graph_skips_low_priority_promotional_content_early(tmp_path: Path) -> None:
    profile = Settings(active_profile="sahinbey").load_tenant_profile()
    graph, tracer = _build_graph()
    renderer = _StubCardRenderer()
    uc = ProducePostFromClusterUseCase(graph=graph, renderer=renderer)

    cluster = EventClusterEntity(
        canonical_title="Özel mağaza açılışı sponsorlu reklam duyurusu",
        category=EventCategory.BELEDIYE,
        district="Şahinbey",
    )
    pkg = await uc.execute(profile, cluster, [], output_dir=tmp_path)

    assert pkg.should_publish is False
    assert pkg.executed_nodes == ["fact_checker", "geo_classifier", "skip_post"]
    assert pkg.rendered_paths == []
    # Art director was skipped -> only 2 LLM calls instead of 3!
    assert len(tracer.recorded_spans) == 2


async def test_graph_enforces_noir_memorial_on_condolence_story(tmp_path: Path) -> None:
    profile = Settings(active_profile="sahinbey").load_tenant_profile()
    graph, _ = _build_graph()
    renderer = _StubCardRenderer()
    uc = ProducePostFromClusterUseCase(graph=graph, renderer=renderer)

    cluster = EventClusterEntity(
        canonical_title="Şahinbey'in sevilen emekli öğretmeni vefat etti",
        category=EventCategory.VEFAT_TAZIYE,
        district="Şahinbey",
    )
    pkg = await uc.execute(profile, cluster, [], output_dir=tmp_path)

    assert pkg.should_publish is True
    assert isinstance(pkg.card_payload, MemorialCardPayload)
    assert pkg.card_payload.theme == VisualTheme.NOIR_MEMORIAL
    # Memorial card does not need GenAI background generation!
    assert "genai_background" not in pkg.executed_nodes
