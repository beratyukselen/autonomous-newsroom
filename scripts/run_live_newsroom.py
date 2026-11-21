"""Live runner: Scrape Gaziantep/Şahinbey -> Gemini Dedup -> LangGraph -> 1080x1350 PNG."""

import asyncio
from pathlib import Path
from uuid import uuid4

import structlog

from newsroom.application.use_cases import (
    ProducePostFromClusterUseCase,
    build_article_scrapers_for_profile,
)
from newsroom.core.config import get_settings
from newsroom.core.logging import configure_logging
from newsroom.domain.entities import EventClusterEntity, RawArticleEntity
from newsroom.domain.rules import infer_initial_category
from newsroom.infrastructure.ai import (
    GeoRelevanceFilter,
    NewsroomMultiAgentGraph,
    cosine_similarity,
    create_embedding_provider,
    create_llm_client,
    create_llmops_tracer,
    prepare_article_embedding_text,
)
from newsroom.infrastructure.renderer import PlaywrightCardRenderer
from newsroom.infrastructure.scrapers import (
    MultiSourceIngestionOrchestrator,
    ResilientHttpClient,
    extract_opengraph_and_body,
)
from newsroom.infrastructure.vision import create_image_generator

logger = structlog.get_logger(__name__)


async def run_live_cycle(
    max_posts: int = 2,
    output_dir: Path = Path("output/live_ai"),
) -> None:
    """Execute a live real-news cycle with active Gemini API credentials."""
    settings = get_settings()
    configure_logging(log_level=settings.log_level, json_logs=False)
    profile = settings.load_tenant_profile()

    embedder = create_embedding_provider(settings)
    llm_client = create_llm_client(settings)
    image_gen = create_image_generator(settings)
    tracer = create_llmops_tracer(settings)

    print(
        f"\n🚀 Live Newsroom Başlatıldı | Embedder={type(embedder).__name__} "
        f"| LLM={type(llm_client).__name__} | ImageGen={type(image_gen).__name__}"
    )

    # 1. Multi-source live scraping across Gaziantep & Şahinbey feeds
    scrapers = build_article_scrapers_for_profile(profile, max_items_per_source=6)
    orchestrator = MultiSourceIngestionOrchestrator(scrapers)
    raw_items = await orchestrator.collect_all()
    print(f"🕷️  {len(scrapers)} kaynaktan {len(raw_items)} canlı haber çekildi.")

    # 2. Geo-relevance filter + prioritize stories with real news images & Şahinbey scope
    geo_filter = GeoRelevanceFilter(profile)
    candidates = []
    for item in raw_items:
        geo = geo_filter.evaluate(item.title, item.content, source_name=item.source_name)
        if not geo.is_relevant:
            continue
        score = (3 if geo.scope == "PRIMARY_DISTRICT" else 1) + (2 if item.media_urls else 0)
        candidates.append((score, geo, item))

    candidates.sort(key=lambda row: row[0], reverse=True)
    print(f"📍 Coğrafi filtreyi geçen {len(candidates)} Gaziantep/Şahinbey haberi bulundu.")

    # 3. Real Gemini Embedding + Semantic Deduplication clustering
    clusters: list[tuple[EventClusterEntity, list[RawArticleEntity], list[float]]] = []
    threshold = profile.deduplication.similarity_threshold

    for _, geo, item in candidates[:12]:
        embed_text = prepare_article_embedding_text(item.title, item.content)
        vec = await embedder.embed_text(embed_text)

        matched_idx: int | None = None
        best_sim = -1.0
        for idx, (_, _, c_vec) in enumerate(clusters):
            sim = cosine_similarity(vec, c_vec)
            if sim > best_sim:
                best_sim = sim
                matched_idx = idx

        article_ent = RawArticleEntity(
            source_id=uuid4(),
            external_id=item.external_id,
            title=item.title,
            content=item.content,
            media_urls=list(item.media_urls),
            embedding=vec,
            published_at=item.published_at,
        )

        if matched_idx is not None and best_sim >= threshold:
            clusters[matched_idx][1].append(article_ent)
            print(f"🔗 Mükerrer haber birleştirildi (sim={best_sim:.3f}): {item.title[:65]}")
        else:
            cluster = EventClusterEntity(
                canonical_title=item.title,
                category=infer_initial_category(item.title, item.content),
                district=geo.district or profile.region.primary_district,
                neighborhood=geo.neighborhood,
                latitude=geo.latitude,
                longitude=geo.longitude,
            )
            clusters.append((cluster, [article_ent], vec))

    print(f"🧠 Gemini Embedding ile {len(clusters)} benzersiz olay kümesi oluşturuldu.")

    # 4. Enrich top clusters with og:image & full article prose when missing
    http = ResilientHttpClient(timeout_seconds=10.0, max_retries=2)
    graph = NewsroomMultiAgentGraph(
        llm_client=llm_client,
        image_generator=image_gen,
        tracer=tracer,
    )
    producer = ProducePostFromClusterUseCase(
        graph=graph,
        renderer=PlaywrightCardRenderer(),
    )

    produced_count = 0
    for cluster, articles, _ in clusters:
        if produced_count >= max_posts:
            break

        # Fetch og:image/body if the RSS feed had short content or no photo
        lead_art = articles[0]
        matching_item = next(
            (it for _, _, it in candidates if it.external_id == lead_art.external_id),
            None,
        )
        if matching_item and (not lead_art.media_urls or len(lead_art.content) < 120):
            try:
                force_enc = "iso-8859-9" if "sahinbey.bel.tr" in matching_item.url else None
                detail_html = await http.get_text(matching_item.url, force_encoding=force_enc)
                imgs, body = extract_opengraph_and_body(detail_html, base_url=matching_item.url)
                for img in imgs:
                    if img not in lead_art.media_urls:
                        lead_art.media_urls.append(img)
                if len(body) > len(lead_art.content):
                    lead_art.content = body[:1800]
            except RuntimeError:
                pass

        print(f"\n🤖 LangGraph 3-Ajan Çalışıyor: {cluster.canonical_title}")
        try:
            pkg = await producer.execute(
                profile=profile,
                cluster=cluster,
                source_articles=articles,
                output_dir=output_dir,
            )
        except RuntimeError as exc:
            print(f"   ⚠️  LLM geçici hatası (rate-limit/ağ), sonraki habere geçiliyor: {exc}")
            continue
        if not pkg.should_publish:
            print(f"   ⏭️  Atlandı: {pkg.skip_reason}")
            continue

        produced_count += 1
        cls = pkg.classification
        print(f"   ✅ Düğümler: {' -> '.join(pkg.executed_nodes)}")
        if cls:
            print(
                f"   🎯 Kategori={cls.category.value} | Şablon={cls.recommended_template.value} "
                f"| Tema={cls.recommended_theme.value} | Aciliyet={cls.urgency_score}/10"
            )
        print(f"   🖼️  Üretilen PNG: {[str(p) for p in pkg.rendered_paths]}")
        print(f"   📝 Caption Önizleme:\n{pkg.caption[:280]}...")

    total_in = sum(sp.prompt_tokens for sp in tracer.recorded_spans)
    total_out = sum(sp.completion_tokens for sp in tracer.recorded_spans)
    print(
        f"\n📊 LLMOps Özeti: {len(tracer.recorded_spans)} ajan çağrısı | "
        f"Toplam Input Token: {total_in} | Output Token: {total_out}"
    )


if __name__ == "__main__":
    asyncio.run(run_live_cycle(max_posts=2))
