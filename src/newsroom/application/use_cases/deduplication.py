"""Semantic deduplication & geographic event clustering use case."""

from dataclasses import dataclass

import structlog

from newsroom.core.config import TenantProfile
from newsroom.domain.entities import EventClusterEntity
from newsroom.domain.enums import ClusterStatus, EventCategory
from newsroom.domain.interfaces import (
    EmbeddingProviderPort,
    VectorClusterRepositoryPort,
)
from newsroom.infrastructure.ai import (
    GeoRelevanceFilter,
    prepare_article_embedding_text,
    tr_lower,
)

logger = structlog.get_logger(__name__)

CATEGORY_KEYWORDS: tuple[tuple[EventCategory, tuple[str, ...]], ...] = (
    (EventCategory.VEFAT_TAZIYE, ("vefat", "cenaze", "şehit", "başımız sağ", "hayatını kaybetti")),
    (EventCategory.ECZANE, ("nöbetçi eczane", "eczacı odası", "eczaneler")),
    (EventCategory.ELEKTRIK, ("elektrik kesinti", "toroslar edaş", "enerjisa", "trafo")),
    (EventCategory.SU_KESINTISI, ("su kesinti", "gaski", "isale hattı")),
    (EventCategory.TRAFIK, ("trafik kazası", "zincirleme kaza", "çarpıştı", "devrildi", "kavşak")),
    (
        EventCategory.ASAYIS,
        ("silahlı", "bıçaklı", "gözaltı", "tutuklandı", "yangın", "kundakla", "polis", "cinayet"),
    ),
    (EventCategory.HAVA, ("meteoroloji", "dolu", "sağanak", "fırtına", "süper hücre", "kar yağ")),
    (EventCategory.SPOR, ("gaziantep fk", "stadyum", "süper lig", "teknik direktör", "maç")),
    (
        EventCategory.EKONOMI,
        ("zam geldi", "fiyat", "ücret", "bilet", "akaryakıt", "ekmek", "altın"),
    ),
)


def infer_initial_category(title: str, content: str = "") -> EventCategory:
    """Fast heuristic category assignment before Phase 4 LLM classification refines it."""
    text = tr_lower(f"{title} {content}")
    for category, keywords in CATEGORY_KEYWORDS:
        if any(kw in text for kw in keywords):
            return category
    return EventCategory.BELEDIYE


@dataclass(frozen=True, slots=True)
class DeduplicationReport:
    """Metrics produced by a semantic deduplication & clustering pass."""

    profile_id: str
    articles_evaluated: int
    off_region_skipped: int
    clusters_created: int
    duplicates_merged: int


class SemanticDeduplicationUseCase:
    """Filters articles by region, embeds text, and clusters via pgvector cosine similarity."""

    def __init__(
        self,
        repository: VectorClusterRepositoryPort,
        embedder: EmbeddingProviderPort,
    ) -> None:
        self.repository = repository
        self.embedder = embedder

    async def execute(
        self,
        profile: TenantProfile,
        batch_limit: int = 50,
    ) -> DeduplicationReport:
        """Process unclustered raw articles into deduplicated geographic `EventCluster` records."""
        geo_filter = GeoRelevanceFilter(profile)
        threshold = profile.deduplication.similarity_threshold
        lookback_hours = profile.deduplication.lookback_hours

        unclustered = await self.repository.list_unclustered_articles(limit=batch_limit)
        off_region_skipped = 0
        clusters_created = 0
        duplicates_merged = 0

        for article in unclustered:
            geo = geo_filter.evaluate(title=article.title, content=article.content)
            if not geo.is_relevant:
                off_region_skipped += 1
                logger.debug(
                    "dedup.off_region_skipped",
                    article_id=str(article.id),
                    title=article.title[:80],
                )
                continue

            embed_input = prepare_article_embedding_text(article.title, article.content)
            vector = await self.embedder.embed_text(embed_input)

            nearest = await self.repository.find_most_similar_cluster(
                embedding=vector,
                lookback_hours=lookback_hours,
            )

            if nearest is not None and nearest.similarity >= threshold:
                await self.repository.attach_article_to_cluster(
                    article_id=article.id,
                    cluster_id=nearest.cluster_id,
                    embedding=vector,
                )
                duplicates_merged += 1
                logger.info(
                    "dedup.merged_duplicate",
                    article_id=str(article.id),
                    cluster_id=str(nearest.cluster_id),
                    similarity=round(nearest.similarity, 4),
                )
            else:
                new_cluster = EventClusterEntity(
                    canonical_title=article.title,
                    category=infer_initial_category(article.title, article.content),
                    district=geo.district or profile.region.primary_district,
                    neighborhood=geo.neighborhood,
                    latitude=geo.latitude,
                    longitude=geo.longitude,
                    urgency_score=7 if geo.scope == "PRIMARY_DISTRICT" else 5,
                    status=ClusterStatus.NEW,
                )
                await self.repository.create_cluster_for_article(
                    article_id=article.id,
                    embedding=vector,
                    cluster=new_cluster,
                )
                clusters_created += 1
                logger.info(
                    "dedup.cluster_created",
                    cluster_id=str(new_cluster.id),
                    district=new_cluster.district,
                    neighborhood=new_cluster.neighborhood,
                    category=new_cluster.category.value,
                )

        return DeduplicationReport(
            profile_id=profile.profile_id,
            articles_evaluated=len(unclustered),
            off_region_skipped=off_region_skipped,
            clusters_created=clusters_created,
            duplicates_merged=duplicates_merged,
        )
