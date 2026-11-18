"""Unit tests for SemanticDeduplicationUseCase, cosine thresholds, and geo-filtering."""

from uuid import UUID, uuid4

from newsroom.application.use_cases import (
    SemanticDeduplicationUseCase,
    infer_initial_category,
)
from newsroom.core.config import Settings
from newsroom.domain.entities import EventClusterEntity, RawArticleEntity
from newsroom.domain.enums import EventCategory
from newsroom.domain.interfaces.ai import SimilarityMatch
from newsroom.infrastructure.ai import cosine_similarity


class _InMemoryVectorClusterRepo:
    """In-memory pgvector cosine search simulator for fast deterministic unit tests."""

    def __init__(self, initial_articles: list[RawArticleEntity]) -> None:
        self.articles: dict[UUID, RawArticleEntity] = {a.id: a for a in initial_articles}
        self.clusters: dict[UUID, EventClusterEntity] = {}

    async def list_unclustered_articles(self, limit: int = 50) -> list[RawArticleEntity]:
        return [a for a in self.articles.values() if a.cluster_id is None][:limit]

    async def find_most_similar_cluster(
        self,
        embedding: list[float],
        lookback_hours: int = 24,
    ) -> SimilarityMatch | None:
        del lookback_hours
        best: SimilarityMatch | None = None
        for art in self.articles.values():
            if art.cluster_id is None or art.embedding is None:
                continue
            sim = cosine_similarity(embedding, art.embedding)
            if best is None or sim > best.similarity:
                cluster = self.clusters[art.cluster_id]
                best = SimilarityMatch(
                    cluster_id=art.cluster_id,
                    canonical_title=cluster.canonical_title,
                    similarity=sim,
                    matched_article_id=art.id,
                )
        return best

    async def attach_article_to_cluster(
        self,
        article_id: UUID,
        cluster_id: UUID,
        embedding: list[float],
    ) -> None:
        self.articles[article_id].cluster_id = cluster_id
        self.articles[article_id].embedding = embedding

    async def create_cluster_for_article(
        self,
        article_id: UUID,
        embedding: list[float],
        cluster: EventClusterEntity,
    ) -> EventClusterEntity:
        self.clusters[cluster.id] = cluster
        self.articles[article_id].cluster_id = cluster.id
        self.articles[article_id].embedding = embedding
        return cluster


class _ControlledEmbedder:
    """Returns predetermined unit vectors by substring to test exact threshold boundaries."""

    def __init__(self, mapping: dict[str, list[float]]) -> None:
        self._mapping = mapping
        self.calls: int = 0

    @property
    def dimension(self) -> int:
        return 3

    async def embed_text(self, text: str) -> list[float]:
        self.calls += 1
        for key, vec in self._mapping.items():
            if key in text:
                return vec
        return [0.0, 0.0, 1.0]

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [await self.embed_text(t) for t in texts]


def test_infer_initial_category_rules() -> None:
    assert infer_initial_category("Karataş'ta zincirleme trafik kazası") == EventCategory.TRAFIK
    assert infer_initial_category("Toplu taşıma ücretlerine zam geldi") == EventCategory.EKONOMI
    assert (
        infer_initial_category("GASKİ ana isale hattı su kesintisi") == EventCategory.SU_KESINTISI
    )
    assert infer_initial_category("Şahinbey Belediyesi yeni park açtı") == EventCategory.BELEDIYE


async def test_semantic_deduplication_skips_off_region_and_merges_above_threshold() -> None:
    profile = Settings(active_profile="sahinbey").load_tenant_profile()
    src_id = uuid4()

    off_region = RawArticleEntity(
        source_id=src_id,
        external_id="ext-ist",
        title="İstanbul Boğazı'nda yoğun sis nedeniyle vapur seferleri iptal",
        content="İstanbul'da deniz ulaşımı aksadı.",
    )
    crash_source_a = RawArticleEntity(
        source_id=src_id,
        external_id="ext-kaza-1",
        title="Karataş Mahallesi'nde zincirleme trafik kazası",
        content="Şahinbey Karataş'ta 3 araç çarpıştı.",
    )
    crash_source_b = RawArticleEntity(
        source_id=src_id,
        external_id="ext-kaza-2",
        title="Şahinbey Karataş'ta feci kaza: 3 otomobil birbirine girdi",
        content="Olay yerine ambulans sevk edildi.",
    )
    bus_hike = RawArticleEntity(
        source_id=src_id,
        external_id="ext-zam",
        title="Gaziantep'te toplu taşıma ücretlerine zam geldi",
        content="Tam bilet 45 TL oldu.",
    )

    repo = _InMemoryVectorClusterRepo([off_region, crash_source_a, crash_source_b, bus_hike])
    # cos([1, 0, 0], [0.95, 0.3122, 0]) = 0.95 >= 0.82 (same event -> merge!)
    # cos([1, 0, 0], [0.0, 1.0, 0.0]) = 0.0 < 0.82 (distinct event -> new cluster!)
    embedder = _ControlledEmbedder(
        {
            "zincirleme": [1.0, 0.0, 0.0],
            "birbirine girdi": [0.95, 0.31225, 0.0],
            "zam geldi": [0.0, 1.0, 0.0],
        }
    )

    use_case = SemanticDeduplicationUseCase(repository=repo, embedder=embedder)
    report = await use_case.execute(profile)

    assert report.articles_evaluated == 4
    assert report.off_region_skipped == 1
    assert report.clusters_created == 2
    assert report.duplicates_merged == 1
    # Critical cost check: off-region article MUST NOT consume an embedding call!
    assert embedder.calls == 3

    # Verify both crash reports share the exact same EventCluster with Karataş coordinates!
    assert crash_source_a.cluster_id is not None
    assert crash_source_b.cluster_id == crash_source_a.cluster_id
    crash_cluster = repo.clusters[crash_source_a.cluster_id]
    assert crash_cluster.neighborhood == "Karataş"
    assert crash_cluster.category == EventCategory.TRAFIK
    assert crash_cluster.latitude == 37.0185


async def test_cosine_similarity_boundary_0819_vs_0820() -> None:
    profile = Settings(active_profile="sahinbey").load_tenant_profile()
    src_id = uuid4()

    art_base = RawArticleEntity(
        source_id=src_id,
        external_id="b-1",
        title="Şahinbey'de elektrik kesintisi",
        content="Toroslar EDAŞ duyurdu.",
    )
    art_just_below = RawArticleEntity(
        source_id=src_id,
        external_id="b-2",
        title="Şahinbey'de başka bir mahallede elektrik arızası",
        content="Farklı bölge.",
    )
    art_exact_threshold = RawArticleEntity(
        source_id=src_id,
        external_id="b-3",
        title="Şahinbey'de aynı elektrik kesintisi",
        content="Aynı olay.",
    )

    repo = _InMemoryVectorClusterRepo([art_base, art_just_below, art_exact_threshold])
    # cos([1, 0, 0], [0.819, +0.57379, 0]) = 0.819 < 0.82 -> new cluster
    # cos([1, 0, 0], [0.820, -0.57236, 0]) = 0.820 >= 0.82 -> merged into base!
    embedder = _ControlledEmbedder(
        {
            "Toroslar": [1.0, 0.0, 0.0],
            "Farklı bölge": [0.819, 0.57379, 0.0],
            "Aynı olay": [0.820, -0.57236, 0.0],
        }
    )

    use_case = SemanticDeduplicationUseCase(repository=repo, embedder=embedder)
    report = await use_case.execute(profile)

    assert report.clusters_created == 2
    assert report.duplicates_merged == 1
    assert art_just_below.cluster_id != art_base.cluster_id
    assert art_exact_threshold.cluster_id == art_base.cluster_id
