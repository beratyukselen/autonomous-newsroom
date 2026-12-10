"""Regression tests for freshness gating, full-text enrichment, hashtag hygiene, and pruning."""

import os
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4
from zoneinfo import ZoneInfo

import cv2
import numpy as np
import pytest
from pydantic import BaseModel

from newsroom.application.dto.agent_outputs import ArtDirectionPackage, FactCheckSynthesis
from newsroom.domain.entities import GeneratedPostEntity, RawArticleEntity
from newsroom.domain.enums import ApprovalStatus, EventCategory, TemplateType
from newsroom.domain.interfaces.ai import LLMCallResult
from newsroom.domain.interfaces.scrapers import ScrapedArticleData
from newsroom.domain.rules import append_source_attribution
from newsroom.infrastructure.ai.langfuse_tracer import LangfuseHttpTracer
from newsroom.infrastructure.ai.newsroom_graph import NewsroomMultiAgentGraph
from newsroom.infrastructure.db.json_state_repository import JsonFilePostRepository
from newsroom.infrastructure.scrapers.rss_scraper import (
    _is_bot_challenge_html,
    extract_opengraph_and_body,
    extract_published_at_from_html,
)
from newsroom.infrastructure.vision.genai_image import LocalAtmosphericBackgroundGenerator

# Ensure scripts/ is importable for direct helper testing
_SCRIPTS_DIR = str(Path(__file__).resolve().parents[2] / "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import serverless_runner  # noqa: E402


class _FakeHttpClient:
    """Stub async HTTP fetcher mapping URL -> HTML text."""

    def __init__(self, responses: dict[str, str]) -> None:
        self.responses = responses
        self.requested_urls: list[str] = []

    async def get_text(self, url: str, force_encoding: str | None = None) -> str:
        del force_encoding
        self.requested_urls.append(url)
        if url not in self.responses:
            msg = f"HTTP 404 for {url}"
            raise RuntimeError(msg)
        return self.responses[url]


def test_extract_body_cascades_past_tiny_article_stub_and_strips_boilerplate() -> None:
    html = """
    <html>
      <head>
        <meta property="og:image" content="https://cdn.example.com/court.jpg" />
        <meta name="datePublished" content="2026-12-10T12:51:25+03:00" />
      </head>
      <body>
        <nav><p>Menü navigasyon öğesi çok uzun olsa bile atlanmalıdır mutlaka.</p></nav>
        <article><span>Kısa kart</span></article>
        <div class="news-content">
          <p>Gaziantep'in Şahinbey ilçesinde 1. Ağır Ceza Mahkemesi'nde görülen davada
          tutuklu sanık Mehmet Fatih G. hakim karşısına çıktı.</p>
          <p>Olayda yaralanan Kerem A., sanığın kendisine "Bana abi diyeceksiniz" diyerek
          silah doğrulttuğunu anlattı.</p>
          <p>Mahkeme heyeti sanığın tutukluluk halinin devamına karar vererek
          duruşmayı erteledi.</p>
          <p>Gazetevatan.com haber içerikleri izin alınmadan, kaynak gösterilerek dahi
          iktibas edilemez.</p>
        </div>
        <footer><p>Tüm hakları saklıdır, çerez politikası kapsamında veriler işlenir.</p></footer>
      </body>
    </html>
    """
    imgs, body = extract_opengraph_and_body(html, base_url="https://www.olaymedya.com/test")
    dt = extract_published_at_from_html(html, media_urls=imgs)

    assert imgs == ["https://cdn.example.com/court.jpg"]
    assert "Mehmet Fatih G." in body
    assert "tutukluluk halinin devamına" in body
    assert "iktibas edilemez" not in body
    assert "çerez politikası" not in body
    assert "Menü navigasyon" not in body
    assert dt is not None
    assert (dt.year, dt.month, dt.day) == (2026, 12, 10)


def test_extract_body_falls_back_to_jsonld_article_body_and_newsarticle_date() -> None:
    article_body = (
        "Süper Lig&apos;in 5. haftasında Gaziantep FK, 14 Eylül Pazartesi günü "
        "Fenerbahçe&#39;yi konuk edecek. Forma göğüs sponsoru yerine Spor Şehri "
        "Gaziantep yazısı yer alacak."
    )
    html = f"""
    <html>
      <head>
        <script type="application/ld+json">
        {{
          "@context": "https://schema.org",
          "@graph": [
            {{"@type": "WebSite", "name": "Test Site"}},
            {{
              "@type": "NewsArticle",
              "datePublished": "2026-09-12T17:26:20+03:00",
              "dateModified": "2026-12-10T10:00:00+03:00",
              "articleBody": "{article_body}"
            }}
          ]
        }}
        </script>
      </head>
      <body><div>No p tags here</div></body>
    </html>
    """
    _, body = extract_opengraph_and_body(html)
    dt = extract_published_at_from_html(html)

    assert dt is not None
    assert (dt.year, dt.month, dt.day) == (2026, 9, 12)
    assert "Süper Lig'in 5. haftasında" in body
    assert "Fenerbahçe'yi konuk edecek" in body


def test_bot_challenge_detector_identifies_cloudflare_and_403_pages() -> None:
    assert _is_bot_challenge_html("<html><head><title>Just a moment...</title></head></html>")
    assert _is_bot_challenge_html(
        "<html><title>403 Forbidden</title><body>Access Denied</body></html>"
    )
    assert not _is_bot_challenge_html(
        "<html><body>" + ("Gaziantep haber metni. " * 25) + "</body></html>"
    )


async def test_stage2_rejects_old_google_news_article_even_when_rss_pubdate_looks_fresh() -> None:
    """Reproduces the exact 12 Eylül Gazete Vatan archive bug reported by the editor."""
    now_utc = datetime.now(UTC)
    old_date_iso = (now_utc - timedelta(days=90)).isoformat()
    stale_publisher_html = f"""
    <html>
      <head>
        <meta name="datePublished" content="{old_date_iso}" />
        <meta property="og:image" content="https://image.gazetevatan.com/fk.jpg" />
      </head>
      <body>
        <article>
          <p>Süper Lig'in 5. haftasında Fenerbahçe, Gaziantep FK deplasmanına çıkacak.</p>
          <p>Gaziantep FK formasının göğsünde Spor Şehri Gaziantep yazacağı ifade edildi.</p>
        </article>
      </body>
    </html>
    """

    ext_id = "gnews-stale-fk"
    raw = ScrapedArticleData(
        source_name="Google News RSS — Gaziantep Son Dakika",
        external_id=ext_id,
        url="https://news.google.com/rss/articles/CBMiFakeToken",
        title="Gaziantep FK, Fenerbahçe maçı öncesi kararı verdi - Gazete Vatan",
        summary="Gaziantep FK, Fenerbahçe maçı öncesi kararı verdi",
        content="Gaziantep FK, Fenerbahçe maçı öncesi kararı verdi",
        published_at=now_utc,  # Google News lied with today's pubDate!
        has_verified_published_at=True,
    )
    art = RawArticleEntity(
        source_id=uuid4(),
        external_id=ext_id,
        title=raw.title,
        content=raw.content,
        media_urls=[],
        source_name=raw.source_name,
        url=raw.url,
        published_at=now_utc,
    )

    async def _fake_gnews_resolver(_url: str) -> tuple[str, str]:
        return (
            "https://www.gazetevatan.com/sehirler/gaziantep/gaziantep-fk-2406687",
            stale_publisher_html,
        )

    survived = await serverless_runner.enrich_and_verify_cluster_articles(
        [art],
        {ext_id: raw},
        http=_FakeHttpClient({}),  # type: ignore[arg-type]
        max_age_hours=36.0,
        local_tz=ZoneInfo("Europe/Istanbul"),
        gnews_resolver=_fake_gnews_resolver,
    )
    assert survived == []


async def test_stage2_fetches_full_body_for_rss_article_with_153_char_teaser() -> None:
    """Reproduces the exact Olay Medya 'Bana abi diyeceksiniz' 153-char RSS truncation bug."""
    now_utc = datetime.now(UTC)
    fresh_iso = (now_utc - timedelta(hours=2)).isoformat()
    url = "https://www.olaymedya.com/asayis/17425373/gaziantepte-bana-abi-diyeceksiniz-cinayeti"
    full_html = f"""
    <html>
      <head>
        <meta property="article:published_time" content="{fresh_iso}" />
        <meta property="og:image" content="https://cdn.olaymedya.com/news/149962.jpg" />
      </head>
      <body>
        <article>
          <p>Gaziantep'te İzzettin Balaban'ın hayatını kaybettiği, Kerem A.'nın yaralandığı
          davada tutuklu sanık Mehmet Fatih G. 1. Ağır Ceza Mahkemesi'nde hakim karşısına çıktı.</p>
          <p>Yaralanan Kerem A., sanığın kendisine "Bana abi diyeceksiniz" diyerek silah
          doğrulttuğunu ve ateş etmeye çalıştığını anlattı.</p>
          <p>Sanık Mehmet Fatih G. ise savunmasında suçlamaları reddederek, "Kerem'in anlattığı
          her şey yalan, kendisi bana silah dayadı" dedi.</p>
          <p>Mahkeme heyeti eksik hususların giderilmesine ve sanığın tutukluluk halinin
          devamına karar vererek duruşmayı erteledi.</p>
        </article>
      </body>
    </html>
    """
    short_teaser = (
        "Gaziantep Şahinbey'de 'Bana abi diyeceksiniz' diyerek İzzettin Balaban'ı öldürüp "
        "Kerem A.'yı yaraladığı iddia edilen tutuklu sanık hakim karşısına çıktı."
    )
    assert len(short_teaser) > 120  # Old threshold skipped enrichment!

    ext_id = "olay-17425373"
    raw = ScrapedArticleData(
        source_name="Olay Medya Gaziantep",
        external_id=ext_id,
        url=url,
        title='Gaziantep\'te "Bana abi diyeceksiniz" cinayeti!',
        summary=short_teaser,
        content=short_teaser,
        media_urls=["https://cdn.olaymedya.com/news/149962.jpg"],
        published_at=now_utc - timedelta(hours=2),
        has_verified_published_at=True,
    )
    art = RawArticleEntity(
        source_id=uuid4(),
        external_id=ext_id,
        title=raw.title,
        content=short_teaser,
        media_urls=list(raw.media_urls),
        source_name=raw.source_name,
        url=url,
        published_at=raw.published_at,
    )
    fake_http = _FakeHttpClient({url: full_html})

    survived = await serverless_runner.enrich_and_verify_cluster_articles(
        [art],
        {ext_id: raw},
        http=fake_http,  # type: ignore[arg-type]
        max_age_hours=36.0,
        local_tz=ZoneInfo("Europe/Istanbul"),
    )

    assert len(survived) == 1
    assert fake_http.requested_urls == [url]
    assert "Mehmet Fatih G." in survived[0].content
    assert "tutukluluk halinin devamına" in survived[0].content
    assert len(survived[0].content) > 400


async def test_stage2_drops_unresolved_google_news_stub() -> None:
    now_utc = datetime.now(UTC)
    ext_id = "gnews-blocked"
    raw = ScrapedArticleData(
        source_name="Google News",
        external_id=ext_id,
        url="https://news.google.com/rss/articles/CBMiBlocked",
        title="Gaziantep'te önemli gelişme - Gazete",
        summary="Gaziantep'te önemli gelişme",
        content="Gaziantep'te önemli gelişme",
        published_at=now_utc,
        has_verified_published_at=True,
    )
    art = RawArticleEntity(
        source_id=uuid4(),
        external_id=ext_id,
        title=raw.title,
        content=raw.content,
        media_urls=[],
        source_name=raw.source_name,
        url=raw.url,
        published_at=now_utc,
    )

    async def _blocked_resolver(_url: str) -> None:
        return None

    survived = await serverless_runner.enrich_and_verify_cluster_articles(
        [art],
        {ext_id: raw},
        http=_FakeHttpClient({}),  # type: ignore[arg-type]
        max_age_hours=36.0,
        local_tz=ZoneInfo("Europe/Istanbul"),
        gnews_resolver=_blocked_resolver,
    )
    assert survived == []


class _StaleEventStubLLM:
    """Stub LLM whose FactChecker flags an archived September match as stale."""

    async def generate_structured[T: BaseModel](
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
    ) -> LLMCallResult[T]:
        del system_prompt, user_prompt
        assert response_model is FactCheckSynthesis
        fc = FactCheckSynthesis(
            verified_summary="14 Eylül tarihli eski Süper Lig maçı duyurusu.",
            key_facts=["14 Eylül Pazartesi oynanacak maç bugüne göre 3 ay eskidir."],
            source_count=1,
            confidence_score=0.95,
            is_stale_event=True,
            stale_reason="Haber 14 Eylül tarihli eski arşiv maç duyurusudur.",
        )
        return LLMCallResult(
            parsed=response_model.model_validate(fc.model_dump()),
            model_name="stub-stale-llm",
            prompt_tokens=100,
            completion_tokens=40,
            latency_ms=10.0,
        )


async def test_graph_short_circuits_stale_event_right_after_fact_checker() -> None:
    tracer = LangfuseHttpTracer()
    graph = NewsroomMultiAgentGraph(
        llm_client=_StaleEventStubLLM(),
        image_generator=LocalAtmosphericBackgroundGenerator(),
        tracer=tracer,
    )
    state = await graph.run(
        cluster_id="stale-1",
        canonical_title="Gaziantep FK, Fenerbahçe maçı öncesi kararı verdi",
        source_texts=["14 Eylül Pazartesi günü Fenerbahçe'yi konuk edecek."],
    )
    assert state["should_publish"] is False
    assert state["executed_nodes"] == ["fact_checker", "skip_post"]
    assert "stale/archived" in str(state["skip_reason"])
    assert len(tracer.recorded_spans) == 1


def test_full_caption_deduplicates_inline_and_trailing_hashtags_with_source_credit() -> None:
    art = ArtDirectionPackage(
        headline_white="BANA ABİ DİYECEKSİNİZ",
        headline_accent="DAVASINDA KARAR ÇIKTI",
        subheadline="1. Ağır Ceza Mahkemesi tutukluluk halinin devamına karar verdi.",
        instagram_caption=(
            "Gaziantep 1. Ağır Ceza Mahkemesi'nde sanık Mehmet Fatih G. hakim karşısına çıktı.\n\n"
            "Mahkeme tutukluluk halinin devamına karar verdi. Sizce bu karar yerinde mi?\n\n"
            "#Gaziantep #Şahinbey #SonDakika #Asayiş"
        ),
        hashtags=["#Gaziantep", "#şahinbey", "#Asayiş", "#Mahkeme", "GaziantepHaber"],
    )

    combined = append_source_attribution(art.full_caption_with_hashtags(), ["Olay Medya"])
    blocks = combined.split("\n\n")
    hashtag_blocks = [b for b in blocks if b.strip().startswith("#")]

    assert len(hashtag_blocks) == 1
    assert combined.count("📰 Kaynak:") == 1
    assert blocks[-2] == "📰 Kaynak: Olay Medya"
    assert blocks[-1] == "#Gaziantep #şahinbey #Asayiş #Mahkeme #GaziantepHaber #SonDakika"


async def test_repo_fingerprints_and_background_pruning_and_png_cleanup(tmp_path: Path) -> None:
    state_path = tmp_path / "newsroom_state.json"
    media_dir = tmp_path / "media"
    bg_dir = media_dir / "backgrounds"
    bg_dir.mkdir(parents=True)
    (media_dir / ".gitkeep").write_text("", encoding="utf-8")

    # Create a real tiny PNG and verify _export_jpegs converts & removes source PNG
    sample_png = media_dir / "sahinbey_test.png"
    img = np.zeros((32, 32, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    sample_png.write_bytes(buf.tobytes())

    jpegs = serverless_runner._export_jpegs([sample_png])
    assert len(jpegs) == 1
    assert jpegs[0].suffix == ".jpg"
    assert jpegs[0].exists()
    assert not sample_png.exists()

    # Create an old orphan background & an active background
    old_bg = bg_dir / "bg_old_orphan.jpg"
    active_bg = bg_dir / "bg_active.jpg"
    old_bg.write_bytes(b"old")
    active_bg.write_bytes(b"active")
    old_ts = (datetime.now(UTC) - timedelta(days=30)).timestamp()
    os.utime(old_bg, (old_ts, old_ts))

    repo = JsonFilePostRepository(state_path)
    post = GeneratedPostEntity(
        cluster_id=uuid4(),
        template_type=TemplateType.BREAKING_NEWS,
        template_payload={
            "title": 'Gaziantep\'te "Bana abi diyeceksiniz" cinayeti!',
            "background_image": str(active_bg),
            "rendered_paths": [str(jpegs[0])],
        },
        rendered_image_path=str(jpegs[0]),
        caption=(
            "Şahinbey'de İzzettin Balaban'ın öldüğü davada sanık Mehmet Fatih G. "
            "hakim karşısına çıktı.\n\n#Gaziantep #Şahinbey"
        ),
        approval_status=ApprovalStatus.PENDING,
    )
    await repo.create_post(post, category=EventCategory.ASAYIS)

    fps = repo.get_recent_post_fingerprints(hours=48)
    assert len(fps) == 1
    assert "Bana abi diyeceksiniz" in fps[0]
    assert "İzzettin Balaban" in fps[0]
    assert "#Gaziantep" not in fps[0]

    repo.prune_old_records(keep_days=14, media_dir=media_dir)
    assert not old_bg.exists()
    assert active_bg.exists()
    assert (media_dir / ".gitkeep").exists()


async def test_cmd_handle_action_notifies_telegram_on_instagram_oauth_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent_messages: list[str] = []

    class _FakeNotifier:
        async def notify_status(self, message: str, **_kwargs: Any) -> None:
            sent_messages.append(message)

    class _FailingWorkflow:
        reviewer = _FakeNotifier()
        last_regenerated_post_id = None

        async def handle_editor_action(self, *_args: Any, **_kwargs: Any) -> str:
            msg = (
                'Instagram Graph API error (401): {"error":{"message":"Session invalidated",'
                '"code":190,"type":"OAuthException"}}'
            )
            raise RuntimeError(msg)

    monkeypatch.setattr(serverless_runner, "_build_workflow", lambda *_a, **_kw: _FailingWorkflow())

    with pytest.raises(RuntimeError, match="OAuthException"):
        await serverless_runner.cmd_handle_action(
            tmp_path,
            action="publish",
            post_id_raw=str(uuid4()),
            text_b64="",
        )

    assert len(sent_messages) == 1
    assert "İşlem başarısız oldu (publish)" in sent_messages[0]
    assert "INSTAGRAM_ACCESS_TOKEN" in sent_messages[0]
