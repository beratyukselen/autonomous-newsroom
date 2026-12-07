"""$0/month Serverless CLI entrypoint run by GitHub Actions Cron & Telegram Webhook Dispatch."""

import argparse
import asyncio
import base64
import html
import re
from datetime import datetime
from pathlib import Path
from typing import cast
from uuid import UUID, uuid4
from zoneinfo import ZoneInfo

import structlog

from newsroom.application.use_cases import (
    EditorialPublishingUseCase,
    ProducePostFromClusterUseCase,
    build_article_scrapers_for_profile,
    build_outage_caption,
    build_pharmacy_caption,
)
from newsroom.core.config import Settings, TenantProfile, get_settings
from newsroom.core.logging import configure_logging
from newsroom.domain.entities import EventClusterEntity, RawArticleEntity
from newsroom.domain.enums import ApprovalStatus, EventCategory, TemplateType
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
    EditorActionName,
    TelegramEditorNotifier,
    build_editor_keyboard,
    create_instagram_publisher,
    create_telegram_notifier,
    ensure_jpeg_asset,
    sync_media_to_git_cdn,
)
from newsroom.infrastructure.renderer import PlaywrightCardRenderer
from newsroom.infrastructure.scrapers import (
    GaskiWaterOutageScraper,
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
    force_hitl: bool = False,
) -> EditorialPublishingUseCase:
    if force_hitl:
        profile.publishing.auto_approve_templates = []
    return EditorialPublishingUseCase(
        profile=profile,
        repository=repo,
        reviewer=create_telegram_notifier(settings),
        publisher=create_instagram_publisher(settings),
        public_media_base_url=settings.public_media_base_url,
        renderer=PlaywrightCardRenderer(),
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


def _is_duplicate_of_recent_title(
    candidate_title: str,
    candidate_vec: list[float],
    recent_entries: list[tuple[str, set[str], list[float]]],
    *,
    similarity_threshold: float = 0.78,
) -> bool:
    """Return True if candidate matches a story already sent to Telegram within 48 hours."""
    cand_tokens = _significant_title_tokens(candidate_title)
    for _, rec_tokens, rec_vec in recent_entries:
        if cosine_similarity(candidate_vec, rec_vec) >= similarity_threshold:
            return True
        if cand_tokens and rec_tokens:
            shared = cand_tokens & rec_tokens
            union = cand_tokens | rec_tokens
            if len(shared) >= 3 and (len(shared) / len(union)) >= 0.45:
                return True
            # Also catch identical distinctive stats + topic (e.g. "3 bin 414 sosyal konut"),
            # while ignoring calendar years (2020-2035) and day numbers (1-31) that collide easily.
            shared_nums = {
                t
                for t in shared
                if t.isdigit() and len(t) >= 2 and not (2020 <= int(t) <= 2035) and int(t) > 31
            }
            if shared_nums and len(shared) >= 2:
                return True
    return False


def _export_jpegs(paths: list[Path]) -> list[Path]:
    """Ensure sibling sRGB JPEG files exist for Meta Graph API CDN publishing."""
    return [ensure_jpeg_asset(p) for p in paths]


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
    raw_items = await MultiSourceIngestionOrchestrator(scrapers).collect_all()
    unseen_items = [item for item in raw_items if not repo.is_article_seen(item.external_id)]
    print(f"🕷️ {len(raw_items)} haber çekildi, {len(unseen_items)} yeni (görülmemiş) haber var.")
    if not unseen_items:
        if notify_empty:
            await workflow.reviewer.notify_status(
                f"ℹ️ 16 kaynak tarandı ({len(raw_items)} haber kontrol edildi) ancak şu an "
                "henüz işlenmemiş yeni bir Şahinbey/Gaziantep haberi düşmemiş. Biraz sonra "
                "tekrar /haber yazabilirsin!"
            )
        return

    recent_sources, recent_categories = repo.get_recent_editorial_history(limit=5)
    max_age_hours = float(profile.publishing.max_article_age_hours)
    local_tz = ZoneInfo(profile.timezone)
    geo_filter = GeoRelevanceFilter(profile)
    candidates = []
    stale_ids: list[str] = []
    for item in unseen_items:
        # Stage 1 Freshness Gate: immediately drop stale RSS or URL-dated archive items
        if item.has_verified_published_at and not is_article_fresh(
            item.published_at, max_age_hours=max_age_hours
        ):
            stale_ids.append(item.external_id)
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
                f"ℹ️ 16 kaynak tarandı ({len(unseen_items)} yeni içerik incelendi) ancak "
                "güncel ve Şahinbey/Gaziantep odağına uyan yeni bir haber bulunamadı."
            )
        return

    embedder = create_embedding_provider(settings)
    threshold = profile.deduplication.similarity_threshold
    top_candidates = candidates[:20]
    recent_titles = repo.get_recent_post_titles(hours=48)
    all_texts = [
        *(
            prepare_article_embedding_text(item.title, item.content)
            for _, _, item in top_candidates
        ),
        *recent_titles,
    ]
    all_vectors = await asyncio.gather(*(embedder.embed_text(txt) for txt in all_texts))
    vectors = all_vectors[: len(top_candidates)]
    recent_vectors = all_vectors[len(top_candidates) :]
    recent_entries = [
        (title, _significant_title_tokens(title), vec)
        for title, vec in zip(recent_titles, recent_vectors, strict=True)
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
        repo.mark_articles_seen([*stale_ids, *cross_run_dup_ids])
        if notify_empty:
            await workflow.reviewer.notify_status(
                "ℹ️ 16 kaynak tarandı; gelen yeni haberler son 48 saatte zaten işlenen "
                "konuların tekrarı olduğu için elendi. Yeni gelişme düşer düşmez otomatik "
                "gelecek veya biraz sonra tekrar /haber yazabilirsin!"
            )
        return

    # Rank by viral Explore score + multi-source corroboration bonus (+14 per extra outlet)
    clusters.sort(
        key=lambda row: (
            row[3] + min(len(row[1]) - 1, 3) * 14.0,
            len(row[1]),
            any(bool(a.media_urls) for a in row[1]),
        ),
        reverse=True,
    )

    http = ResilientHttpClient(timeout_seconds=10.0, max_retries=2)
    graph = NewsroomMultiAgentGraph(
        llm_client=create_llm_client(settings),
        image_generator=create_image_generator(settings),
        tracer=create_llmops_tracer(settings),
    )
    producer = ProducePostFromClusterUseCase(
        graph=graph,
        renderer=PlaywrightCardRenderer(),
        photo_auditor=create_photo_auditor(settings),
    )

    submitted = 0
    seen_ids: list[str] = []
    for cluster, articles, _, _ in clusters:
        if submitted >= max_posts:
            break
        lead = articles[0]
        seen_ids.extend(a.external_id for a in articles)
        matched_raw = next(
            (it for _, _, it in candidates if it.external_id == lead.external_id),
            None,
        )
        # Stage 2 Mandatory Freshness Gate & Real-Publisher Photo Enrichment
        needs_date_check = matched_raw is not None and not matched_raw.has_verified_published_at
        is_gnews = matched_raw is not None and "news.google.com" in matched_raw.url.lower()
        if matched_raw and (
            needs_date_check or is_gnews or not lead.media_urls or len(lead.content) < 120
        ):
            try:
                detail_html = ""
                effective_url = matched_raw.url
                if is_gnews:
                    # Resolve Google News JS redirect via Playwright so we get the REAL publisher
                    # photo & body instead of Google News's giant `G` wrapper icon!
                    resolved = await resolve_google_news_article(matched_raw.url)
                    if resolved is not None:
                        effective_url, detail_html = resolved
                        lead.url = effective_url
                else:
                    enc = "iso-8859-9" if "sahinbey.bel.tr" in matched_raw.url else None
                    detail_html = await http.get_text(matched_raw.url, force_encoding=enc)

                if detail_html:
                    imgs, body = extract_opengraph_and_body(detail_html, base_url=effective_url)
                    for img in imgs:
                        if img not in lead.media_urls and not is_placeholder_or_logo_media(img):
                            lead.media_urls.append(img)
                    if len(body) > len(lead.content):
                        lead.content = body[:1800]
                    if needs_date_check:
                        verified_dt = extract_published_at_from_html(
                            detail_html,
                            media_urls=lead.media_urls,
                        )
                        if verified_dt is None:
                            print(
                                f"⏭️ Yayın tarihi doğrulanamadığı için atlandı: "
                                f"{cluster.canonical_title[:55]}"
                            )
                            continue
                        if not is_article_fresh(verified_dt, max_age_hours=max_age_hours):
                            date_str = verified_dt.astimezone(local_tz).strftime("%d.%m.%Y %H:%M")
                            print(
                                f"⏭️ Eski haber elendi ({date_str} > {int(max_age_hours)}s): "
                                f"{cluster.canonical_title[:55]}"
                            )
                            continue
                        lead.published_at = verified_dt
                elif needs_date_check:
                    print(
                        f"⏭️ Yayın tarihi doğrulanamadığı için atlandı: "
                        f"{cluster.canonical_title[:55]}"
                    )
                    continue
            except RuntimeError:
                if needs_date_check:
                    print(
                        f"⏭️ Detay sayfası okunamadığı için tarih doğrulanamadı, atlandı: "
                        f"{cluster.canonical_title[:55]}"
                    )
                    continue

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

    repo.mark_articles_seen([*stale_ids, *cross_run_dup_ids, *seen_ids])
    repo.prune_old_records(keep_days=14, media_dir=media_dir)
    if submitted == 0 and notify_empty:
        await workflow.reviewer.notify_status(
            "ℹ️ 16 kaynak tarandı; aday haberler güncellik/Keşfet kalite eşiğini "
            "geçemediği için yeni taslak oluşturulmadı. Biraz sonra tekrar /haber yazabilirsin!"
        )


async def cmd_pharmacy(state_dir: Path) -> None:
    """Render today's live Şahinbey on-duty pharmacy card and auto-publish (or HITL)."""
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
    png_paths = await PlaywrightCardRenderer().render_card(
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
    else:
        print(f"💊 Nöbetçi eczane kartı Telegram'a gönderildi: post_id={outcome.post_id}")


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

    if action in {"publish", "queue", "regen", "reject"}:
        pid = UUID(post_id_raw)
        typed_action = cast("EditorActionName", action)
        reply_html = await workflow.handle_editor_action(pid, typed_action)
        if action == "regen":
            # Ensure newly regenerated PNG(s) also have sibling JPEGs for GitHub CDN publishing
            target_pid = workflow.last_regenerated_post_id or pid
            updated = await repo.get_post(target_pid)
            if updated is not None:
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
    sub.add_parser("drain-queue")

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
