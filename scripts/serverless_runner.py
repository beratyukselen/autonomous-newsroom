"""$0/month Serverless CLI entrypoint run by GitHub Actions Cron & Telegram Webhook Dispatch."""

import argparse
import asyncio
import base64
import contextlib
import html
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import cast
from uuid import UUID, uuid4
from zoneinfo import ZoneInfo

import structlog

from newsroom.application.dto.agent_outputs import _tr_upper
from newsroom.application.use_cases import (
    EditorialPublishingUseCase,
    ProducePostFromClusterUseCase,
    build_article_scrapers_for_profile,
    build_outage_caption,
    build_pharmacy_caption,
)
from newsroom.core.config import Settings, TenantProfile, get_settings
from newsroom.core.logging import configure_logging
from newsroom.domain.content_safety import evaluate_content_safety
from newsroom.domain.entities import EventClusterEntity, GeneratedPostEntity, RawArticleEntity
from newsroom.domain.enums import ApprovalStatus, EventCategory, TemplateType
from newsroom.domain.interfaces.scrapers import ScrapedArticleData
from newsroom.domain.rules import (
    EditorialCandidate,
    compute_explore_score,
    extract_source_key,
    infer_initial_category,
    infer_initial_urgency,
    is_article_fresh,
    is_placeholder_or_logo_media,
)
from newsroom.infrastructure.ai import (
    GaziantepQuizGenerator,
    GeoRelevanceFilter,
    NewsroomMultiAgentGraph,
    cosine_similarity,
    create_embedding_provider,
    create_llm_client,
    create_llmops_tracer,
    prepare_article_embedding_text,
)
from newsroom.infrastructure.db import JsonFilePostRepository
from newsroom.infrastructure.publishers import (
    DryRunInstagramPublisher,
    EditorActionName,
    TelegramEditorNotifier,
    build_editor_keyboard,
    create_instagram_publisher,
    create_telegram_notifier,
    ensure_jpeg_asset,
    resolve_public_media_urls,
    sync_media_to_git_cdn,
)
from newsroom.infrastructure.renderer import (
    PlaywrightCardRenderer,
    QuizReelVideoRenderer,
    TurkishQuizVoiceoverSynthesizer,
)
from newsroom.infrastructure.scrapers import (
    GaskiWaterOutageScraper,
    GaziantepMorningBriefScraper,
    GaziantepPharmacyScraper,
    MultiSourceIngestionOrchestrator,
    ResilientHttpClient,
    extract_opengraph_and_body,
    extract_published_at_from_html,
    resolve_google_news_article,
)
from newsroom.infrastructure.vision import create_image_generator, create_photo_auditor

logger = structlog.get_logger(__name__)


def _build_workflow(
    settings: Settings,
    profile: TenantProfile,
    repo: JsonFilePostRepository,
    media_dir: Path,
    *,
    state_dir: Path | None = None,
    force_hitl: bool = False,
) -> EditorialPublishingUseCase:
    if force_hitl:
        profile.publishing.auto_approve_templates = []
    effective_state_dir = state_dir or media_dir.parent

    async def _sync_cdn(paths: Sequence[Path]) -> list[str]:
        return await sync_media_to_git_cdn(
            state_dir=effective_state_dir,
            media_paths=list(paths),
            public_media_base_url=settings.public_media_base_url,
        )

    renderer = PlaywrightCardRenderer()
    return EditorialPublishingUseCase(
        profile=profile,
        repository=repo,
        reviewer=create_telegram_notifier(settings),
        publisher=create_instagram_publisher(settings),
        public_media_base_url=settings.public_media_base_url,
        renderer=renderer,
        story_renderer=renderer,
        cdn_sync_hook=_sync_cdn,
        llm_client=create_llm_client(settings),
        image_generator=create_image_generator(settings),
        regen_output_dir=media_dir,
    )


_DEDUP_TOKEN_RE = re.compile(r"[a-zçğıöşü0-9]+")
_DEDUP_STOPWORDS = frozenset(
    {
        "gaziantep",
        "gaziantepte",
        "gaziantepli",
        "şahinbey",
        "şahinbeyde",
        "şehitkamil",
        "son",
        "dakika",
        "haber",
        "haberi",
        "haberleri",
        "gazetesi",
        "olay",
        "medya",
        "sabah",
        "postası",
        "telgraf",
        "bir",
        "ile",
        "için",
        "daha",
        "kadar",
        "olarak",
        "işte",
        "yeni",
    }
)


def _significant_title_tokens(title: str) -> set[str]:
    """Extract informative lowercase Turkish tokens for cross-outlet duplicate detection."""
    lowered = title.replace("İ", "i").replace("I", "ı").lower()
    return {
        tok
        for tok in _DEDUP_TOKEN_RE.findall(lowered)
        if len(tok) >= 3 and tok not in _DEDUP_STOPWORDS
    }


_BREAKING_OUTCOME_MILESTONES: tuple[str, ...] = (
    "tutuklandı",
    "tutuklama",
    "gözaltına",
    "acı haber",
    "cansız beden",
    "yaşamını yitirdi",
    "hayatını kaybetti",
    "öldü",
    "ölümü",
    "kurtarıldı",
    "bulundu",
    "karar çıktı",
    "müebbet",
    "tahliye",
    "sonuçlandı",
)


def _is_major_breaking_update(candidate_title: str, recent_fingerprint: str) -> bool:
    """Allow major follow-up milestones (e.g. 'acı haber geldi', '3 kişi tutuklandı') past dedup."""
    cand_low = candidate_title.replace("İ", "i").replace("I", "ı").lower()
    rec_low = recent_fingerprint.replace("İ", "i").replace("I", "ı").lower()
    return any(
        milestone in cand_low and milestone not in rec_low
        for milestone in _BREAKING_OUTCOME_MILESTONES
    )


def _is_duplicate_of_recent_title(
    candidate_title: str,
    candidate_vec: list[float],
    recent_entries: list[tuple[str, set[str], list[float]]],
    *,
    similarity_threshold: float = 0.78,
) -> bool:
    """Return True if candidate matches a story already sent to Telegram within 48 hours."""
    cand_tokens = _significant_title_tokens(candidate_title)
    for rec_text, rec_tokens, rec_vec in recent_entries:
        is_match = False
        if cosine_similarity(candidate_vec, rec_vec) >= similarity_threshold:
            is_match = True
        elif cand_tokens and rec_tokens:
            shared = cand_tokens & rec_tokens
            union = cand_tokens | rec_tokens
            if len(shared) >= 3 and (len(shared) / len(union)) >= 0.45:
                is_match = True
            else:
                # Also catch identical distinctive stats + topic (e.g. "3 bin 414 sosyal konut"),
                # while ignoring calendar years (2020-2035) and day numbers (1-31).
                shared_nums = {
                    t
                    for t in shared
                    if t.isdigit() and len(t) >= 2 and not (2020 <= int(t) <= 2035) and int(t) > 31
                }
                if shared_nums and len(shared) >= 2:
                    is_match = True
        if is_match:
            if _is_major_breaking_update(candidate_title, rec_text):
                continue
            return True
    return False


def _trim_at_sentence_boundary(text: str, max_chars: int = 4000) -> str:
    """Trim long article body cleanly on a sentence or paragraph boundary."""
    cleaned = text.strip()
    if len(cleaned) <= max_chars:
        return cleaned
    window = cleaned[:max_chars]
    min_keep = int(max_chars * 0.70)
    best_cut = max(
        window.rfind("\n"),
        window.rfind(". "),
        window.rfind("! "),
        window.rfind("? "),
    )
    if best_cut >= min_keep:
        return window[: best_cut + 1].strip()
    return window.rstrip()


def _export_jpegs(paths: list[Path], *, remove_source_png: bool = True) -> list[Path]:
    """Ensure sibling sRGB JPEG files exist for Meta Graph API CDN publishing.

    Removes redundant intermediate `.png` files once their `.jpg` twin is verified so the
    `serverless-state` git branch stays lightweight.
    """
    exported: list[Path] = []
    for src in paths:
        jpg = ensure_jpeg_asset(src)
        exported.append(jpg)
        if remove_source_png and src.suffix.lower() == ".png" and jpg != src and jpg.exists():
            src.unlink(missing_ok=True)
    return exported


async def enrich_and_verify_cluster_articles(
    articles: list[RawArticleEntity],
    raw_by_ext_id: Mapping[str, ScrapedArticleData],
    *,
    http: ResilientHttpClient,
    max_age_hours: float,
    local_tz: ZoneInfo,
    gnews_resolver: Callable[[str], Awaitable[tuple[str, str] | None]] = (
        resolve_google_news_article
    ),
) -> list[RawArticleEntity]:
    """Fetch real publisher HTML for cluster articles, enrich full prose, and enforce freshness.

    Always verifies the real publisher's `datePublished` metadata whenever detail HTML is
    available (even if Google News RSS or a listing attached a newer re-crawled `pubDate`),
    and fetches full article prose so RSS one-sentence teasers never starve the AI agents.
    """
    verified_articles: list[RawArticleEntity] = []
    for idx, article in enumerate(articles):
        matched_raw = raw_by_ext_id.get(article.external_id)
        if matched_raw is None:
            verified_articles.append(article)
            continue

        needs_date_check = not matched_raw.has_verified_published_at
        is_gnews = "news.google.com" in matched_raw.url.lower()
        # Always fetch the lead article (idx == 0) to verify real publisher datePublished & full
        # body; also enrich up to 2 corroborating articles when their prose or photo is short.
        should_fetch_detail = idx == 0 or (
            idx < 3
            and (
                needs_date_check
                or is_gnews
                or not article.media_urls
                or len(article.content) < 1200
            )
        )
        if not should_fetch_detail:
            verified_articles.append(article)
            continue

        detail_html = ""
        effective_url = matched_raw.url
        try:
            if is_gnews:
                resolved = await gnews_resolver(matched_raw.url)
                if resolved is not None:
                    effective_url, detail_html = resolved
                    article.url = effective_url
            else:
                enc = "iso-8859-9" if "sahinbey.bel.tr" in matched_raw.url else None
                detail_html = await http.get_text(matched_raw.url, force_encoding=enc)
        except RuntimeError:
            detail_html = ""

        if detail_html:
            imgs, body = extract_opengraph_and_body(detail_html, base_url=effective_url)
            for img in imgs:
                if img not in article.media_urls and not is_placeholder_or_logo_media(img):
                    article.media_urls.append(img)
            if len(body) > len(article.content):
                article.content = _trim_at_sentence_boundary(body, max_chars=4000)

            # Mandatory real-publisher freshness verification regardless of RSS pubDate!
            verified_dt = extract_published_at_from_html(
                detail_html,
                media_urls=article.media_urls,
            )
            if verified_dt is not None:
                if not is_article_fresh(verified_dt, max_age_hours=max_age_hours):
                    date_str = verified_dt.astimezone(local_tz).strftime("%d.%m.%Y %H:%M")
                    print(
                        f"⏭️ Eski haber elendi ({date_str} > {int(max_age_hours)}s): "
                        f"{article.title[:55]}"
                    )
                    continue
                article.published_at = verified_dt
            elif needs_date_check:
                print(f"⏭️ Yayın tarihi doğrulanamadığı için atlandı: {article.title[:55]}")
                continue
        else:
            if needs_date_check:
                print(
                    f"⏭️ Detay sayfası okunamadığı için tarih doğrulanamadı, atlandı: "
                    f"{article.title[:55]}"
                )
                continue
            if is_gnews and len(article.content) < 250:
                print(
                    f"⏭️ Google News hedef sayfası doğrulanamadığı için atlandı: "
                    f"{article.title[:55]}"
                )
                continue

        verified_articles.append(article)

    return verified_articles


async def cmd_news_slot(
    state_dir: Path,
    max_posts: int,
    *,
    notify_empty: bool = False,
) -> None:
    """Scrape fresh Gaziantep/Şahinbey stories, deduplicate, pick top Explore, send to Telegram."""
    settings = get_settings()
    profile = settings.load_tenant_profile()
    media_dir = state_dir / "media"
    media_dir.mkdir(parents=True, exist_ok=True)
    repo = JsonFilePostRepository(state_dir / "newsroom_state.json")

    workflow = _build_workflow(settings, profile, repo, media_dir, force_hitl=True)
    stats = await repo.get_today_publish_stats(since_utc=workflow._today_start_utc())
    if stats.published_ai_today >= profile.publishing.max_daily_ai_posts:
        msg = (
            f"ℹ️ Bugünkü günlük AI haber kotası doldu ({stats.published_ai_today}/"
            f"{profile.publishing.max_daily_ai_posts}); yeni tarama atlandı."
        )
        print(msg)
        if notify_empty:
            await workflow.reviewer.notify_status(msg)
        return

    scrapers = build_article_scrapers_for_profile(profile, max_items_per_source=6)
    source_count_label = f"{len(scrapers)} kaynak"
    raw_items = await MultiSourceIngestionOrchestrator(scrapers).collect_all()
    unseen_items = [item for item in raw_items if not repo.is_article_seen(item.external_id)]
    print(f"🕷️ {len(raw_items)} haber çekildi, {len(unseen_items)} yeni (görülmemiş) haber var.")
    if not unseen_items:
        if notify_empty:
            await workflow.reviewer.notify_status(
                f"ℹ️ {source_count_label} tarandı ({len(raw_items)} haber kontrol edildi) ancak "
                "şu an henüz işlenmemiş yeni bir Şahinbey/Gaziantep haberi düşmemiş. Biraz sonra "
                "tekrar /haber yazabilirsin!"
            )
        return

    recent_sources, recent_categories = repo.get_recent_editorial_history(limit=5)
    max_age_hours = float(profile.publishing.max_article_age_hours)
    local_tz = ZoneInfo(profile.timezone)
    geo_filter = GeoRelevanceFilter(profile)
    candidates = []
    stale_ids: list[str] = []
    safety_blocked_ids: list[str] = []
    for item in unseen_items:
        # Stage 1 Freshness Gate: immediately drop stale RSS or URL-dated archive items
        if item.has_verified_published_at and not is_article_fresh(
            item.published_at, max_age_hours=max_age_hours
        ):
            stale_ids.append(item.external_id)
            continue
        # Stage 1 Meta Content Safety Gate: immediately drop suicide/CSAM/graphic gore
        safety = evaluate_content_safety(f"{item.title} {item.content}")
        if safety.is_blocked:
            safety_blocked_ids.append(item.external_id)
            print(
                f"🛡️ Meta ihlal riski nedeniyle elendi ({','.join(safety.categories)}): "
                f"{item.title[:60]}"
            )
            continue
        geo = geo_filter.evaluate(item.title, item.content, source_name=item.source_name)
        if not geo.is_relevant:
            continue
        inferred_cat = infer_initial_category(item.title, item.content)
        inferred_urgency = (
            9
            if geo.scope == "NATIONAL_CRITICAL"
            else infer_initial_urgency(inferred_cat, item.title, item.content)
        )
        item.media_urls = [u for u in item.media_urls if not is_placeholder_or_logo_media(u)]
        pre_score = compute_explore_score(
            EditorialCandidate(
                cluster_id=item.external_id,
                category=inferred_cat,
                urgency_score=inferred_urgency,
                source_count=1,
                has_real_media=bool(item.media_urls),
                is_primary_district=geo.scope == "PRIMARY_DISTRICT",
                has_neighborhood_match=bool(geo.neighborhood),
            )
        )
        # Anti-monotony source & category diversity penalty so consecutive runs rotate outlets
        src_key = extract_source_key(url=item.url, source_name=item.source_name)
        if recent_sources and src_key == recent_sources[0]:
            pre_score -= 18.0
        elif src_key in recent_sources[:3]:
            pre_score -= 10.0
        if recent_categories and inferred_cat == recent_categories[0] and inferred_urgency < 9:
            pre_score -= 6.0
        candidates.append((round(pre_score, 1), geo, item))

    candidates.sort(key=lambda row: row[0], reverse=True)
    if stale_ids:
        print(
            f"🧹 {len(stale_ids)} eski arşiv haberi (>{int(max_age_hours)} saat) ön elemede elendi."
        )
    if not candidates:
        print("ℹ️ Coğrafi filtreyi ve güncellik kapısını geçen yeni haber bulunamadı.")
        repo.mark_articles_seen([it.external_id for it in unseen_items])
        if notify_empty:
            await workflow.reviewer.notify_status(
                f"ℹ️ {source_count_label} tarandı ({len(unseen_items)} yeni içerik incelendi) "
                "ancak güncel ve Şahinbey/Gaziantep odağına uyan yeni bir haber bulunamadı."
            )
        return

    embedder = create_embedding_provider(settings)
    threshold = profile.deduplication.similarity_threshold
    top_candidates = candidates[:20]
    recent_fingerprints = repo.get_recent_post_fingerprints(hours=48)
    all_texts = [
        *(
            prepare_article_embedding_text(item.title, item.content)
            for _, _, item in top_candidates
        ),
        *recent_fingerprints,
    ]
    all_vectors = await asyncio.gather(*(embedder.embed_text(txt) for txt in all_texts))
    vectors = all_vectors[: len(top_candidates)]
    recent_vectors = all_vectors[len(top_candidates) :]
    recent_entries = [
        (fp, _significant_title_tokens(fp), vec)
        for fp, vec in zip(recent_fingerprints, recent_vectors, strict=True)
    ]

    clusters: list[tuple[EventClusterEntity, list[RawArticleEntity], list[float], float]] = []
    cross_run_dup_ids: list[str] = []
    for (cand_score, geo, item), vec in zip(top_candidates, vectors, strict=True):
        if recent_entries and _is_duplicate_of_recent_title(
            item.title,
            vec,
            recent_entries,
            similarity_threshold=min(threshold, 0.78),
        ):
            cross_run_dup_ids.append(item.external_id)
            continue
        best_idx: int | None = None
        best_sim = -1.0
        for idx, (_, _, c_vec, _) in enumerate(clusters):
            sim = cosine_similarity(vec, c_vec)
            if sim > best_sim:
                best_sim = sim
                best_idx = idx

        article_ent = RawArticleEntity(
            source_id=uuid4(),
            external_id=item.external_id,
            title=item.title,
            content=item.content,
            media_urls=list(item.media_urls),
            source_name=item.source_name,
            url=item.url,
            embedding=vec,
            published_at=item.published_at,
        )
        if best_idx is not None and best_sim >= threshold:
            existing_cluster, existing_articles, existing_vec, existing_score = clusters[best_idx]
            existing_articles.append(article_ent)
            clusters[best_idx] = (
                existing_cluster,
                existing_articles,
                existing_vec,
                max(existing_score, cand_score),
            )
        else:
            cluster = EventClusterEntity(
                canonical_title=item.title,
                category=infer_initial_category(item.title, item.content),
                district=geo.district or profile.region.primary_district,
                neighborhood=geo.neighborhood,
                latitude=geo.latitude,
                longitude=geo.longitude,
            )
            clusters.append((cluster, [article_ent], vec, cand_score))

    if cross_run_dup_ids:
        print(f"🧹 {len(cross_run_dup_ids)} haber son 48 saatte benzeri işlendiği için atlandı.")
    if not clusters:
        print("ℹ️ Son 48 saatlik tekrar filtresinden sonra yeni haber kalmadı.")
        repo.mark_articles_seen([*stale_ids, *safety_blocked_ids, *cross_run_dup_ids])
        if notify_empty:
            await workflow.reviewer.notify_status(
                f"ℹ️ {source_count_label} tarandı; gelen yeni haberler son 48 saatte zaten "
                "işlenen konuların tekrarı olduğu için elendi. Yeni gelişme düşer düşmez otomatik "
                "gelecek veya biraz sonra tekrar /haber yazabilirsin!"
            )
        return

    # Rank by viral Explore score + multi-source corroboration (+14/outlet) + authentic real photo
    # priority (+18 when cluster has a real newsroom photo, minimizing artificial AI drawings).
    def _has_authentic_non_agency_photo(cluster_articles: list[RawArticleEntity]) -> bool:
        from newsroom.domain.rules import is_agency_protected_media

        for art in cluster_articles:
            txt = f"{art.title} {art.content}"
            for img_url in art.media_urls:
                if (
                    img_url
                    and not is_placeholder_or_logo_media(img_url)
                    and not is_agency_protected_media(
                        img_url,
                        source_name=art.source_name or "",
                        article_text=txt,
                    )
                ):
                    return True
        return False

    clusters.sort(
        key=lambda row: (
            row[3]
            + min(len(row[1]) - 1, 3) * 14.0
            + (18.0 if _has_authentic_non_agency_photo(row[1]) else 0.0),
            _has_authentic_non_agency_photo(row[1]),
            len(row[1]),
        ),
        reverse=True,
    )

    http = ResilientHttpClient(timeout_seconds=10.0, max_retries=2)
    graph = NewsroomMultiAgentGraph(
        llm_client=create_llm_client(settings),
        image_generator=create_image_generator(settings),
        tracer=create_llmops_tracer(settings),
        min_urgency_score=profile.publishing.min_explore_urgency,
    )
    producer = ProducePostFromClusterUseCase(
        graph=graph,
        renderer=PlaywrightCardRenderer(),
        photo_auditor=create_photo_auditor(settings),
    )

    raw_by_ext_id = {it.external_id: it for _, _, it in candidates}
    submitted = 0
    seen_ids: list[str] = []
    for cluster, articles, _, _ in clusters:
        if submitted >= max_posts:
            break
        seen_ids.extend(a.external_id for a in articles)
        # Stage 2 Mandatory Full-Text Enrichment & Real-Publisher Freshness Verification
        verified_articles = await enrich_and_verify_cluster_articles(
            articles,
            raw_by_ext_id,
            http=http,
            max_age_hours=max_age_hours,
            local_tz=local_tz,
        )
        if not verified_articles:
            continue
        articles = verified_articles
        if all(a.title != cluster.canonical_title for a in articles):
            cluster.canonical_title = articles[0].title

        try:
            pkg = await producer.execute(
                profile=profile,
                cluster=cluster,
                source_articles=articles,
                output_dir=media_dir,
            )
        except Exception as exc:
            print(f"⚠️ Küme üretilemedi ({cluster.canonical_title[:50]}): {exc}")
            continue

        if not pkg.should_publish or pkg.classification is None or not pkg.rendered_paths:
            print(f"⏭️ Ajan kararıyla atlandı: {pkg.skip_reason}")
            continue

        jpg_paths = _export_jpegs(pkg.rendered_paths)
        cls = pkg.classification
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

        source_urls = [
            candidate_url
            for a in articles
            for candidate_url in (a.url or a.external_id,)
            if candidate_url and candidate_url.startswith(("http://", "https://"))
        ]
        safety_review_note = (
            "🛡️ Meta İhlal Kalkanı — temizlenen ifadeler:\n• " + "\n• ".join(pkg.safety_notes[:8])
            if pkg.safety_notes
            else None
        )
        outcome = await workflow.submit_post(
            cluster_id=cluster.id,
            title=cluster.canonical_title,
            category=cls.category,
            template_type=(
                pkg.card_payload.template_type
                if pkg.card_payload is not None
                else TemplateType.BREAKING_NEWS
            ),
            rendered_paths=jpg_paths,
            caption=pkg.caption,
            district=cls.district,
            neighborhood=cls.neighborhood,
            urgency_score=cls.urgency_score,
            source_count=len(articles),
            has_real_media=any(bool(a.media_urls) for a in articles),
            source_urls=source_urls,
            template_payload=template_payload,
            review_notes=safety_review_note,
        )
        if outcome.approval_status == ApprovalStatus.REJECTED:
            print(
                f"⏭️ Keşfet eşiğinin altında kaldı (urgency={cls.urgency_score}): "
                f"{cluster.canonical_title[:55]}"
            )
            continue

        submitted += 1
        print(
            f"✅ Telegram'a gönderildi: post_id={outcome.post_id} "
            f"| explore={outcome.explore_score} | msg={outcome.telegram_message_id}"
        )

    repo.mark_articles_seen([*stale_ids, *safety_blocked_ids, *cross_run_dup_ids, *seen_ids])
    repo.prune_old_records(keep_days=14, media_dir=media_dir)
    if submitted == 0 and notify_empty:
        await workflow.reviewer.notify_status(
            f"ℹ️ {source_count_label} tarandı; aday haberler güncellik/Keşfet kalite eşiğini "
            "geçemediği için yeni taslak oluşturulmadı. Biraz sonra tekrar /haber yazabilirsin!"
        )


async def cmd_pharmacy(state_dir: Path) -> None:
    """Render today's live Şahinbey on-duty pharmacy card and publish (Story-only or Feed+Story)."""
    settings = get_settings()
    profile = settings.load_tenant_profile()
    now_local = datetime.now(ZoneInfo(profile.timezone))
    date_slug = now_local.strftime("%Y%m%d")
    time_slug = now_local.strftime("%H%M")
    marker = f"pharmacy:{date_slug}"

    media_dir = state_dir / "media"
    media_dir.mkdir(parents=True, exist_ok=True)
    repo = JsonFilePostRepository(state_dir / "newsroom_state.json")
    if repo.is_daily_marker_published(marker):
        print(f"ℹ️ Bugünkü nöbetçi eczane kartı zaten Instagram'da yayınlanmış ({marker}).")
        return

    district = profile.region.primary_district
    payload = await GaziantepPharmacyScraper().fetch_duty_card(district=district)
    renderer = PlaywrightCardRenderer()
    png_paths = await renderer.render_card(
        payload=payload,
        output_dir=media_dir,
        filename_prefix=f"{profile.profile_id}_pharmacy_{date_slug}_{time_slug}",
    )
    jpg_paths = _export_jpegs(png_paths)
    caption = build_pharmacy_caption(
        profile,
        date_label=payload.duty_start_label,
        pharmacy_count=len(payload.pharmacies),
    )

    auto_publish = TemplateType.PHARMACY_DUTY.value in set(
        profile.publishing.auto_approve_templates
    )

    # Story-only mode keeps the main Instagram profile grid clean (no daily routine low-like cards)
    # while still delivering every on-duty pharmacy to followers' 9:16 Stories every evening.
    if auto_publish and profile.publishing.pharmacy_story_only:
        publisher = create_instagram_publisher(settings)
        notifier = create_telegram_notifier(settings)
        allow_fallback = isinstance(publisher, DryRunInstagramPublisher)
        story_jpegs: list[Path] = []
        for idx, card_jpg in enumerate(jpg_paths, start=1):
            story_png = (
                media_dir / f"{profile.profile_id}_pharmacy_{date_slug}_{time_slug}_story_{idx}.png"
            )
            await renderer.render_story_reshare(
                post_image=card_jpg,
                output_path=story_png,
                instagram_handle=profile.instagram_handle,
                brand_name=_tr_upper(profile.display_name),
                location_badge=f"GAZİANTEP / {_tr_upper(district)}",
                slide_count=len(jpg_paths),
                cta_primary="NÖBETÇİ ECZANELER",
                cta_secondary="KAYDET & PAYLAŞ",
                footer_chip="NÖBETÇİ ECZANE",
            )
            story_jpegs.append(_export_jpegs([story_png])[0])
            # Clean up intermediate 4:5 card JPEG once framed into 9:16 Story JPEG
            card_jpg.unlink(missing_ok=True)

        try:
            if not allow_fallback:
                await sync_media_to_git_cdn(
                    state_dir=state_dir,
                    media_paths=story_jpegs,
                    public_media_base_url=settings.public_media_base_url,
                )
            story_urls = resolve_public_media_urls(
                story_jpegs,
                settings.public_media_base_url,
                allow_local_fallback=allow_fallback,
                convert_local_png_to_jpeg=False,
            )
            published_ids: list[str] = []
            last_res = None
            for s_url in story_urls:
                last_res = await publisher.publish_story(s_url)
                published_ids.append(last_res.media_id)
        except Exception as exc:
            with contextlib.suppress(Exception):
                await notifier.notify_status(
                    "⚠️ <b>Nöbetçi Eczane otomatik hikayesi başarısız oldu:</b>\n"
                    f"<code>{html.escape(str(exc)[:300])}</code>"
                )
            raise

        assert last_res is not None
        entity = GeneratedPostEntity(
            cluster_id=uuid4(),
            template_type=TemplateType.PHARMACY_DUTY,
            template_payload={
                "title": f"{payload.duty_start_label} — {district} Nöbetçi Eczaneler",
                "is_story_only": True,
                "utility_kind": "PHARMACY_STORY",
                "rendered_paths": [str(p) for p in story_jpegs],
                "story_image_path": str(story_jpegs[0]),
                "story_media_id": published_ids[0],
                "story_media_ids": published_ids,
            },
            rendered_image_path=str(story_jpegs[0]),
            caption=caption,
            approval_status=ApprovalStatus.AUTO_APPROVED,
            instagram_media_id=published_ids[0],
            published_at=last_res.published_at,
        )
        saved = await repo.create_post(entity, category=EventCategory.ECZANE)
        repo.set_daily_marker(marker, str(saved.id))
        mode_tag = " [DRY-RUN]" if last_res.dry_run else ""
        ids_str = ", ".join(f"<code>{mid}</code>" for mid in published_ids)
        await notifier.notify_status(
            f"💊 <b>Nöbetçi Eczaneler Hikayede Otomatik Yayınlandı{mode_tag}!</b>\n"
            f"🏥 {len(payload.pharmacies)} eczane ({len(story_jpegs)} hikaye — ana akış temiz)\n"
            f"🆔 Hikaye ID: {ids_str}"
        )
        print(
            f"💊 Nöbetçi eczane kartı yalnızca Hikayede yayınlandı: "
            f"stories={published_ids} | pharmacies={len(payload.pharmacies)}"
        )
        return

    workflow = _build_workflow(
        settings,
        profile,
        repo,
        media_dir,
        force_hitl=not auto_publish,
    )
    try:
        if auto_publish:
            await sync_media_to_git_cdn(
                state_dir=state_dir,
                media_paths=jpg_paths,
                public_media_base_url=settings.public_media_base_url,
            )
        outcome = await workflow.submit_post(
            cluster_id=uuid4(),
            title=f"{payload.duty_start_label} — {district} Nöbetçi Eczaneler",
            category=EventCategory.ECZANE,
            template_type=TemplateType.PHARMACY_DUTY,
            rendered_paths=jpg_paths,
            caption=caption,
            district=district,
            urgency_score=8,
            source_urls=["https://www.gaziantepeo.org.tr/nobetci-eczaneler"],
            template_payload={"card_payload": payload.model_dump(mode="json")},
        )
    except Exception as exc:
        await workflow.reviewer.notify_status(
            f"⚠️ <b>Nöbetçi Eczane otomatik yayını başarısız oldu:</b>\n"
            f"<code>{html.escape(str(exc)[:300])}</code>"
        )
        raise

    repo.set_daily_marker(marker, str(outcome.post_id))
    if outcome.published_result is not None:
        print(
            f"💊 Nöbetçi eczane kartı otomatik yayınlandı: "
            f"media_id={outcome.published_result.media_id}"
        )
        # Also auto-publish the daily Pharmacy Duty card to 9:16 Instagram Story
        try:
            story_reply = await workflow.handle_editor_action(outcome.post_id, "publish_story")
            await workflow.reviewer.notify_status(story_reply)
            print("📲 Nöbetçi eczane kartı otomatik olarak Instagram Hikayesinde de paylaşıldı.")
        except Exception as exc:
            logger.warning("pharmacy.auto_story_failed", error=str(exc)[:220])
            with contextlib.suppress(Exception):
                await workflow.reviewer.notify_status(
                    "⚠️ <b>Nöbetçi Eczane akışta yayınlandı ancak otomatik hikaye "
                    f"paylaşılamadı:</b>\n<code>{html.escape(str(exc)[:260])}</code>"
                )
    else:
        print(f"💊 Nöbetçi eczane kartı Telegram'a gönderildi: post_id={outcome.post_id}")


async def cmd_morning_brief(state_dir: Path) -> None:
    """Render & auto-publish daily 9:16 Gaziantep Morning Brief Story (Weather+FX+Fuel)."""
    settings = get_settings()
    profile = settings.load_tenant_profile()
    now_local = datetime.now(ZoneInfo(profile.timezone))
    date_slug = now_local.strftime("%Y%m%d")
    marker = f"morning_brief:{date_slug}"

    media_dir = state_dir / "media"
    media_dir.mkdir(parents=True, exist_ok=True)
    repo = JsonFilePostRepository(state_dir / "newsroom_state.json")
    if repo.is_daily_marker_published(marker):
        print(f"ℹ️ Bugünkü Günaydın Şahinbey hikayesi zaten yayınlanmış ({marker}).")
        return

    coords = profile.region.center_coordinates
    scraper = GaziantepMorningBriefScraper()
    notifier = create_telegram_notifier(settings)
    try:
        brief = await scraper.fetch_morning_brief(
            city=profile.region.city,
            district=profile.region.primary_district,
            latitude=coords.latitude,
            longitude=coords.longitude,
            brand_name=profile.display_name,
            instagram_handle=profile.instagram_handle,
        )
    except Exception as exc:
        logger.warning("morning_brief.fetch_failed", error=str(exc)[:220])
        print(f"⚠️ Sabah bülteni verileri alınamadı, tarama atlandı: {exc}")
        return

    story_png = media_dir / f"{profile.profile_id}_morning_{date_slug}.png"
    await PlaywrightCardRenderer().render_morning_brief_story(brief, story_png)
    story_jpg = _export_jpegs([story_png])[0]

    publisher = create_instagram_publisher(settings)
    allow_fallback = isinstance(publisher, DryRunInstagramPublisher)
    try:
        if not allow_fallback:
            await sync_media_to_git_cdn(
                state_dir=state_dir,
                media_paths=[story_jpg],
                public_media_base_url=settings.public_media_base_url,
            )
        story_urls = resolve_public_media_urls(
            [story_jpg],
            settings.public_media_base_url,
            allow_local_fallback=allow_fallback,
            convert_local_png_to_jpeg=False,
        )
        story_res = await publisher.publish_story(story_urls[0])
    except Exception as exc:
        with contextlib.suppress(Exception):
            await notifier.notify_status(
                "⚠️ <b>Günaydın Şahinbey otomatik hikayesi başarısız oldu:</b>\n"
                f"<code>{html.escape(str(exc)[:300])}</code>"
            )
        raise

    entity = GeneratedPostEntity(
        cluster_id=uuid4(),
        template_type=TemplateType.BREAKING_NEWS,
        template_payload={
            "title": f"{brief.date_label} — {brief.greeting}",
            "is_story_only": True,
            "utility_kind": "MORNING_BRIEF",
            "rendered_paths": [str(story_jpg)],
            "story_image_path": str(story_jpg),
            "story_media_id": story_res.media_id,
        },
        rendered_image_path=str(story_jpg),
        caption=f"{brief.greeting} — {brief.date_label}",
        approval_status=ApprovalStatus.AUTO_APPROVED,
        instagram_media_id=story_res.media_id,
        published_at=story_res.published_at,
    )
    saved = await repo.create_post(entity, category=EventCategory.HAVA)
    repo.set_daily_marker(marker, str(saved.id))

    summary_bits: list[str] = []
    if brief.current_temp is not None:
        summary_bits.append(f"🌡️ {brief.current_temp}°C ({brief.current_condition})")
    usd = next((m.value_formatted for m in brief.markets if m.code == "USD"), None)
    gold = next((m.value_formatted for m in brief.markets if m.code == "GA"), None)
    if usd:
        summary_bits.append(f"💵 {usd}")
    if gold:
        summary_bits.append(f"🪙 {gold}")
    if brief.fuels:
        summary_bits.append(f"⛽ {brief.fuels[0].price_formatted}")
    summary_line = "\n" + " | ".join(summary_bits) if summary_bits else ""
    mode_tag = " [DRY-RUN]" if story_res.dry_run else ""

    await notifier.notify_status(
        f"☀️ <b>Günaydın Şahinbey Hikayesi Otomatik Yayınlandı{mode_tag}!</b>{summary_line}\n"
        f"🆔 Hikaye ID: <code>{story_res.media_id}</code>"
    )
    print(f"☀️ Günaydın Şahinbey hikayesi yayınlandı: media_id={story_res.media_id}")


async def cmd_quiz_reel(
    state_dir: Path,
    *,
    topic: str | None = None,
    force: bool = False,
) -> None:
    """Generate a 10-question Gaziantep/Şahinbey kinetic-typography Quiz Reel & send to Telegram."""
    settings = get_settings()
    profile = settings.load_tenant_profile()
    now_local = datetime.now(ZoneInfo(profile.timezone))
    date_slug = now_local.strftime("%Y%m%d")
    time_slug = now_local.strftime("%H%M")
    marker = f"quiz_reel:{date_slug}"

    media_dir = state_dir / "media"
    media_dir.mkdir(parents=True, exist_ok=True)
    repo = JsonFilePostRepository(state_dir / "newsroom_state.json")
    if not force and repo.has_daily_marker(marker):
        print(f"ℹ️ Bugünkü Quiz Reels taslağı zaten oluşturulmuş ({marker}).")
        return

    workflow = _build_workflow(
        settings, profile, repo, media_dir, state_dir=state_dir, force_hitl=True
    )
    try:
        recent_topics, recent_answers = repo.get_quiz_history()
        generator = GaziantepQuizGenerator(
            llm_client=create_llm_client(settings),
            gemini_api_key=settings.gemini_api_key,
        )
        script = await generator.generate(
            profile,
            topic_key=topic,
            recent_topics=recent_topics,
            avoid_answers=recent_answers,
        )

        voiceover = await TurkishQuizVoiceoverSynthesizer(
            gemini_api_key=settings.gemini_api_key,
        ).synthesize_script(script)

        video_out = (
            media_dir / f"{profile.profile_id}_quiz_{script.topic_key}_{date_slug}_{time_slug}.mp4"
        )
        renderer = QuizReelVideoRenderer()
        rendered = renderer.render_reel(script, video_out, voiceover=voiceover)
        caption = script.caption

        checklist_lines = [
            f"{idx}. {q.question} → {q.answer}" for idx, q in enumerate(script.questions, start=1)
        ]
        review_notes = (
            f"🎙️ Ses: {rendered.voice_engine} | ⏱️ Süre: {rendered.duration_seconds:.1f} sn\n"
            + "\n".join(checklist_lines)
        )

        # Pre-sync MP4 & 4:5 cover JPEG to GitHub Raw CDN so Meta can fetch right on approval
        await sync_media_to_git_cdn(
            state_dir=state_dir,
            media_paths=[rendered.video_path, rendered.cover_jpg_path],
            public_media_base_url=settings.public_media_base_url,
        )

        outcome = await workflow.submit_post(
            cluster_id=uuid4(),
            title=f"🎬 {script.header_title} — {script.hook_line_muted} {script.hook_line_accent}",
            category=EventCategory.SPOR if script.topic_key == "spor" else EventCategory.BELEDIYE,
            template_type=TemplateType.VIRAL_CAROUSEL,
            rendered_paths=[rendered.cover_jpg_path],
            video_path=rendered.video_path,
            review_notes=review_notes,
            caption=caption,
            district=profile.region.primary_district,
            urgency_score=8,
            source_count=1,
            has_real_media=True,
            template_payload={
                "media_kind": "REEL",
                "quiz_topic": script.topic_key,
                "voice_engine": rendered.voice_engine,
                "video_path": str(rendered.video_path),
                "cover_image_path": str(rendered.cover_jpg_path),
                "duration_seconds": rendered.duration_seconds,
                "question_count": len(script.questions),
                "quiz_questions": [
                    {"question": q.question, "answer": q.answer} for q in script.questions
                ],
            },
        )
    except Exception as exc:
        with contextlib.suppress(Exception):
            await workflow.reviewer.notify_status(
                "⚠️ <b>Quiz Reels üretimi başarısız oldu:</b>\n"
                f"<code>{html.escape(str(exc)[:300])}</code>"
            )
        raise

    repo.record_quiz_history(script.topic_key, [q.answer for q in script.questions])
    if not force:
        repo.set_daily_marker(marker, str(outcome.post_id))
    repo.prune_old_records(keep_days=14, media_dir=media_dir)
    size_mb = rendered.video_path.stat().st_size / (1024 * 1024)
    print(
        f"🎬 Quiz Reels Telegram'a gönderildi: post_id={outcome.post_id} | "
        f"topic={script.topic_key} | {rendered.duration_seconds:.1f}s | "
        f"{size_mb:.2f} MB | msg={outcome.telegram_message_id}"
    )


async def cmd_outages(state_dir: Path) -> None:
    """Check live GASKİ water outages and auto-publish alert card if active."""
    settings = get_settings()
    profile = settings.load_tenant_profile()
    now_local = datetime.now(ZoneInfo(profile.timezone))
    date_slug = now_local.strftime("%Y%m%d")
    time_slug = now_local.strftime("%H%M")
    marker = f"outages:{date_slug}"

    media_dir = state_dir / "media"
    media_dir.mkdir(parents=True, exist_ok=True)
    repo = JsonFilePostRepository(state_dir / "newsroom_state.json")
    if repo.is_daily_marker_published(marker):
        print(f"ℹ️ Bugünkü su kesintisi kartı zaten Instagram'da yayınlanmış ({marker}).")
        return

    district = profile.region.primary_district
    try:
        scraper = GaskiWaterOutageScraper(
            http_client=ResilientHttpClient(timeout_seconds=12.0, max_retries=2)
        )
        payload = await scraper.fetch_outage_card(district=district)
    except RuntimeError as exc:
        logger.warning("outages.gaski_unreachable", district=district, error=str(exc))
        print(
            "⚠️ GASKİ API geçici olarak erişilemedi (bağlantı zaman aşımı / yurtdışı IP kısıtı), "
            f"bu tarama atlandı: {exc}"
        )
        return
    if payload is None:
        print("ℹ️ Bugün Şahinbey'de aktif GASKİ su kesintisi yok.")
        return

    png_paths = await PlaywrightCardRenderer().render_card(
        payload=payload,
        output_dir=media_dir,
        filename_prefix=f"{profile.profile_id}_outage_{date_slug}_{time_slug}",
    )
    jpg_paths = _export_jpegs(png_paths)
    caption = build_outage_caption(
        profile,
        utility_kind=payload.utility_kind,
        date_label=payload.date_label,
        outage_count=len(payload.outages),
    )

    auto_publish = TemplateType.POWER_OUTAGE.value in set(profile.publishing.auto_approve_templates)
    workflow = _build_workflow(
        settings,
        profile,
        repo,
        media_dir,
        force_hitl=not auto_publish,
    )
    try:
        if auto_publish:
            await sync_media_to_git_cdn(
                state_dir=state_dir,
                media_paths=jpg_paths,
                public_media_base_url=settings.public_media_base_url,
            )
        outcome = await workflow.submit_post(
            cluster_id=uuid4(),
            title=f"{payload.date_label} — {district} GASKİ Su Kesintisi",
            category=EventCategory.SU_KESINTISI,
            template_type=TemplateType.POWER_OUTAGE,
            rendered_paths=jpg_paths,
            caption=caption,
            district=district,
            urgency_score=8,
            source_urls=["https://gaski.gov.tr/"],
            template_payload={"card_payload": payload.model_dump(mode="json")},
        )
    except Exception as exc:
        await workflow.reviewer.notify_status(
            f"⚠️ <b>GASKİ Su Kesintisi otomatik yayını başarısız oldu:</b>\n"
            f"<code>{html.escape(str(exc)[:300])}</code>"
        )
        raise

    repo.set_daily_marker(marker, str(outcome.post_id))
    if outcome.published_result is not None:
        print(
            f"💧 Su kesintisi kartı otomatik yayınlandı: "
            f"media_id={outcome.published_result.media_id}"
        )
    else:
        print(f"💧 Su kesintisi kartı Telegram'a gönderildi: post_id={outcome.post_id}")


async def cmd_drain_queue(state_dir: Path) -> None:
    """Publish at most one scheduled post if daily quota & 120m cooldown allow."""
    settings = get_settings()
    profile = settings.load_tenant_profile()
    media_dir = state_dir / "media"
    repo = JsonFilePostRepository(state_dir / "newsroom_state.json")
    workflow = _build_workflow(settings, profile, repo, media_dir)
    report = await workflow.publish_due_scheduled_posts()
    print(
        f"⏰ Sıra tarandı: checked={report.checked} | published={report.published} "
        f"| deferred={report.deferred} | errors={report.errors}"
    )


async def cmd_handle_action(
    state_dir: Path,
    *,
    action: str,
    post_id_raw: str,
    text_b64: str,
) -> None:
    """Execute a Telegram button callback or text reply dispatched by Cloudflare Worker."""
    settings = get_settings()
    profile = settings.load_tenant_profile()
    media_dir = state_dir / "media"
    media_dir.mkdir(parents=True, exist_ok=True)
    repo = JsonFilePostRepository(state_dir / "newsroom_state.json")
    workflow = _build_workflow(settings, profile, repo, media_dir, force_hitl=True)
    notifier = workflow.reviewer
    chat_id = settings.telegram_editor_chat_id

    decoded_text = ""
    if text_b64:
        decoded_text = base64.b64decode(text_b64.encode("ascii")).decode("utf-8").strip()

    if action == "status":
        summary = await workflow.format_daily_status_summary()
        await notifier.notify_status(summary)
        return

    if action == "cancel":
        popped = repo.pop_pending_edit(chat_id)
        msg = (
            "❎ Açıklama düzenleme iptal edildi."
            if popped is not None
            else "Aktif bir düzenleme işlemi bulunmuyor."
        )
        await notifier.notify_status(msg)
        return

    if action == "edit":
        pid = UUID(post_id_raw)
        repo.set_pending_edit(chat_id, pid)
        edit_prompt = (
            "✏️ Lütfen <b>bu mesajı yanıtlayarak</b> bu gönderi için yeni Instagram açıklamasını "
            "yazıp gönderin.\n<i>İptal etmek için /cancel yazabilirsiniz.</i>"
        )
        if isinstance(notifier, TelegramEditorNotifier):
            from aiogram.types import ForceReply

            await notifier.notify_status(
                edit_prompt,
                reply_markup=ForceReply(
                    selective=False,
                    input_field_placeholder="Yeni Instagram açıklamasını yazın...",
                ),
            )
        else:
            await notifier.notify_status(edit_prompt)
        return

    if action == "text_reply":
        pending_pid = repo.pop_pending_edit(chat_id)
        if pending_pid is None or not decoded_text:
            return
        reply_html = await workflow.handle_editor_action(
            pending_pid,
            "edit",
            new_caption=decoded_text,
        )
        # Re-send confirmation with 5 buttons so editor can immediately publish/queue
        if isinstance(notifier, TelegramEditorNotifier):
            await notifier.notify_status(
                reply_html,
                reply_markup=build_editor_keyboard(pending_pid),
            )
        else:
            await notifier.notify_status(reply_html)
        return

    if action in {"publish", "publish_story", "queue", "regen", "reject"}:
        pid = UUID(post_id_raw)
        typed_action = cast("EditorActionName", action)
        try:
            reply_html = await workflow.handle_editor_action(pid, typed_action)
        except Exception as exc:
            err_text = str(exc)
            token_hint = (
                "\n\n🔑 <i>Instagram erişim token'ı geçersiz veya süresi dolmuş görünüyor. "
                "Meta Developer panelinden yenileyip GitHub Secret "
                "<code>INSTAGRAM_ACCESS_TOKEN</code> değerini güncellemelisin.</i>"
                if (
                    "OAuthException" in err_text
                    or '"code":190' in err_text
                    or "access token" in err_text.lower()
                )
                else ""
            )
            with contextlib.suppress(Exception):
                await notifier.notify_status(
                    f"⚠️ <b>İşlem başarısız oldu ({html.escape(action)}):</b>\n"
                    f"<code>{html.escape(err_text[:350])}</code>{token_hint}"
                )
            raise
        if action == "regen":
            # Ensure newly regenerated PNG(s) also have sibling JPEGs for GitHub CDN publishing
            target_pid = workflow.last_regenerated_post_id or pid
            updated = await repo.get_post(target_pid)
            if (
                updated is not None
                and str(updated.template_payload.get("media_kind", "")).upper() != "REEL"
            ):
                raw_paths = updated.template_payload.get("rendered_paths") or [
                    updated.rendered_image_path
                ]
                jpgs = _export_jpegs([Path(str(p)) for p in raw_paths])
                updated.template_payload["rendered_paths"] = [str(p) for p in jpgs]
                await repo.update_rendered_media(
                    target_pid,
                    rendered_image_path=str(jpgs[0]),
                    template_type=updated.template_type,
                    template_payload=dict(updated.template_payload),
                )
        await notifier.notify_status(reply_html)
        return

    logger.warning("serverless.unknown_action", action=action)


def main() -> None:
    configure_logging(log_level="INFO", json_logs=False)
    parser = argparse.ArgumentParser(description="Autonomous Newsroom $0 Serverless Runner")
    parser.add_argument(
        "--state-dir",
        type=Path,
        default=Path("state"),
        help="Directory holding newsroom_state.json and media/ JPEGs.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_news = sub.add_parser("news-slot")
    p_news.add_argument("--max-posts", type=int, default=1)
    p_news.add_argument("--notify-empty", action="store_true")

    sub.add_parser("pharmacy")
    sub.add_parser("outages")
    sub.add_parser("morning-brief")
    sub.add_parser("drain-queue")

    p_quiz = sub.add_parser("quiz-reel")
    p_quiz.add_argument(
        "--topic",
        default="",
        help="Optional quiz topic (sahinbey, sive, yemek, tarih, gaziantep, spor)",
    )
    p_quiz.add_argument(
        "--force", action="store_true", help="Bypass daily marker for on-demand generation"
    )

    p_act = sub.add_parser("handle-action")
    p_act.add_argument("--action", required=True)
    p_act.add_argument("--post-id", default="")
    p_act.add_argument("--text-b64", default="")

    args = parser.parse_args()
    if args.command == "news-slot":
        asyncio.run(
            cmd_news_slot(
                args.state_dir,
                max_posts=args.max_posts,
                notify_empty=args.notify_empty,
            )
        )
    elif args.command == "pharmacy":
        asyncio.run(cmd_pharmacy(args.state_dir))
    elif args.command == "outages":
        asyncio.run(cmd_outages(args.state_dir))
    elif args.command == "morning-brief":
        asyncio.run(cmd_morning_brief(args.state_dir))
    elif args.command == "quiz-reel":
        asyncio.run(
            cmd_quiz_reel(
                args.state_dir,
                topic=args.topic or None,
                force=args.force,
            )
        )
    elif args.command == "drain-queue":
        asyncio.run(cmd_drain_queue(args.state_dir))
    elif args.command == "handle-action":
        asyncio.run(
            cmd_handle_action(
                args.state_dir,
                action=args.action,
                post_id_raw=args.post_id,
                text_b64=args.text_b64,
            )
        )


if __name__ == "__main__":
    main()
