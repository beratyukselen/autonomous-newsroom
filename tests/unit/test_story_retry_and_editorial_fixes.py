"""Regression tests for Meta 2207006 retry, MEMORIAL_CARD lock, quote cleanup & breaking updates."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import BaseModel

from newsroom.application.dto.agent_outputs import (
    ArtDirectionPackage,
    EditorialClassification,
    FactCheckSynthesis,
)
from newsroom.application.dto.visual_cards import (
    BreakingNewsCardPayload,
    MemorialCardPayload,
    QuoteVoicePayload,
)
from newsroom.core.config import Settings
from newsroom.domain.enums import EventCategory, TemplateType, VisualTheme
from newsroom.domain.interfaces.ai import LLMCallResult
from newsroom.infrastructure.ai.langfuse_tracer import create_llmops_tracer
from newsroom.infrastructure.ai.newsroom_graph import NewsroomMultiAgentGraph
from newsroom.infrastructure.publishers.instagram import MetaInstagramGraphPublisher
from newsroom.infrastructure.vision import create_image_generator


def _load_serverless_runner() -> Any:
    runner_path = Path(__file__).resolve().parents[2] / "scripts" / "serverless_runner.py"
    spec = importlib.util.spec_from_file_location("serverless_runner_mod", runner_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.asyncio
async def test_instagram_publish_story_retries_on_meta_2207006() -> None:
    publish_attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal publish_attempts
        if request.method == "POST" and request.url.path.endswith("/media"):
            return httpx.Response(200, json={"id": "story_container_99"})
        if request.method == "GET" and request.url.path.endswith("/story_container_99"):
            return httpx.Response(200, json={"status_code": "FINISHED"})
        if request.method == "POST" and request.url.path.endswith("/media_publish"):
            publish_attempts += 1
            if publish_attempts < 3:
                return httpx.Response(
                    400,
                    json={
                        "error": {
                            "message": "The requested resource does not exist",
                            "code": 24,
                            "type": "OAuthException",
                            "error_subcode": 2207006,
                            "is_transient": False,
                        }
                    },
                )
            return httpx.Response(200, json={"id": "story_live_777"})
        if request.method == "GET" and request.url.path.endswith("/story_live_777"):
            return httpx.Response(200, json={"permalink": "https://instagram.com/stories/777"})
        return httpx.Response(404)

    pub = MetaInstagramGraphPublisher(
        access_token="token_xyz",
        business_account_id="178414000",
        poll_interval_seconds=0.0,
        transport=httpx.MockTransport(handler),
    )
    res = await pub.publish_story("https://cdn.example.com/pharmacy_story.jpg")
    assert res.media_id == "story_live_777"
    assert publish_attempts == 3


def test_memorial_card_only_used_for_vefat_taziye_and_quotes_are_deduped() -> None:
    art = ArtDirectionPackage(
        kicker="SON DAKİKA",
        headline_white="ŞEHİTKAMİL'DE İŞ MERKEZİNDE",
        headline_accent="KORKUTAN YANGIN",
        subheadline="Dumandan etkilenen 3 kişi hastaneye kaldırıldı.",
        instagram_caption="15 Temmuz Mahallesi'nde çıkan yangında 3 kişi tahliye edildi.",
    )
    asayis_cls = EditorialClassification(
        category=EventCategory.ASAYIS,
        district="Şehitkamil",
        neighborhood="15 Temmuz Mahallesi",
        urgency_score=9,
        recommended_template=TemplateType.MEMORIAL_CARD,
        recommended_theme=VisualTheme.NOIR_MEMORIAL,
        is_sensitive_memorial=True,
        reasoning="Yangın haberi.",
    )
    card = art.to_card_payload(asayis_cls, background_image="bg.jpg")
    assert isinstance(card, BreakingNewsCardPayload)

    vefat_cls = EditorialClassification(
        category=EventCategory.VEFAT_TAZIYE,
        district="Şahinbey",
        urgency_score=7,
        recommended_template=TemplateType.MEMORIAL_CARD,
        recommended_theme=VisualTheme.NOIR_MEMORIAL,
        is_sensitive_memorial=True,
        reasoning="Vefat ilanı.",
    )
    memorial = art.to_card_payload(vefat_cls, background_image="bg.jpg")
    assert isinstance(memorial, MemorialCardPayload)

    quote_art = ArtDirectionPackage(
        kicker="ŞEHİTKAMİL BELEDİYESİ",
        headline_white="Umut Yılmaz",
        headline_accent="Şehitkamil Belediye Başkanı",
        subheadline='""Gaziantep FK birkaç kişinin değil, bu şehrin ortak değeridir.""',
        instagram_caption="Gaziantep FK için destek çağrısı yapıldı.",
    )
    quote_cls = EditorialClassification(
        category=EventCategory.SPOR,
        district="Şehitkamil",
        urgency_score=7,
        recommended_template=TemplateType.QUOTE_VOICE,
        recommended_theme=VisualTheme.OCEAN_CIVIC,
        reasoning="Doğrudan açıklama.",
    )
    quote_card = quote_art.to_card_payload(quote_cls, background_image="bg.jpg")
    assert isinstance(quote_card, QuoteVoicePayload)
    assert not quote_card.quote_text.startswith('"')
    assert not quote_card.quote_text.endswith('"')
    assert quote_card.quote_text.startswith("Gaziantep FK")


@pytest.mark.asyncio
async def test_classifier_node_overrides_memorial_on_injury_only_fire() -> None:
    class _MisclassifyingLLM:
        async def generate_structured[T: BaseModel](
            self,
            *,
            system_prompt: str,
            user_prompt: str,
            response_model: type[T],
        ) -> LLMCallResult[T]:
            if response_model is EditorialClassification:
                parsed = EditorialClassification(
                    category=EventCategory.VEFAT_TAZIYE,
                    district="Şehitkamil",
                    urgency_score=9,
                    recommended_template=TemplateType.MEMORIAL_CARD,
                    recommended_theme=VisualTheme.NOIR_MEMORIAL,
                    is_sensitive_memorial=True,
                    reasoning="Yanlışlıkla taziye seçildi.",
                )
                return LLMCallResult(parsed=parsed, model_name="stub")  # type: ignore[arg-type]
            raise AssertionError(f"Unexpected model: {response_model}")

    graph = NewsroomMultiAgentGraph(
        llm_client=_MisclassifyingLLM(),
        image_generator=create_image_generator(Settings()),
        tracer=create_llmops_tracer(Settings()),
    )
    out = await graph._geo_classifier_node(
        {
            "trace_id": "t1",
            "canonical_title": "Şehitkamil'de iş merkezinde yangın: 3 yaralı",
            "district": "Şehitkamil",
            "fact_check": FactCheckSynthesis(
                verified_summary=(
                    "15 Temmuz Mahallesi'ndeki iş merkezinde çıkan yangında dumandan etkilenen "
                    "3 kişi tahliye edilerek hastaneye kaldırıldı."
                ),
                key_facts=["3 kişi hastaneye kaldırıldı."],
                source_count=2,
                confidence_score=0.95,
            ),
            "executed_nodes": ["fact_checker"],
        }
    )
    cls: EditorialClassification = out["classification"]
    assert cls.is_sensitive_memorial is False
    assert cls.recommended_template == TemplateType.BREAKING_NEWS
    assert cls.recommended_theme == VisualTheme.CRIMSON_ALERT


def test_major_breaking_update_escapes_48h_dedup() -> None:
    runner = _load_serverless_runner()
    morning_fp = (
        "Gaziantep'te 11 Yaşındaki Çocuk Dehşeti... 130 Metrelik Kuyu. "
        "Nizip Kocatepe Mahallesi'nde 130 metrelik sondaj kuyusuna düşen çocuk için "
        "ekipler seferber."
    )
    recent_vec = [1.0, 0.0, 0.0]
    recent_entries = [(morning_fp, runner._significant_title_tokens(morning_fp), recent_vec)]

    # Same morning story from another outlet -> STILL blocked as duplicate
    rehash = "Gaziantep Nizip'te 11 yaşındaki çocuk 130 metrelik sondaj kuyusuna düştü"
    assert runner._is_duplicate_of_recent_title(rehash, [0.95, 0.05, 0.0], recent_entries) is True

    # Major evening breaking outcome #1 ("acı haber") -> MUST pass through!
    tragic_update = "Nizip'te 130 metrelik kuyuya düşen çocuktan 14 saat sonra acı haber geldi"
    assert (
        runner._is_duplicate_of_recent_title(tragic_update, [0.95, 0.05, 0.0], recent_entries)
        is False
    )

    # Major evening breaking outcome #2 ("3 kişi tutuklandı") -> MUST pass through!
    arrest_update = "Nizip'te 130 metrelik kuyuya düşen çocuğun ölümü: 3 kişi tutuklandı"
    assert (
        runner._is_duplicate_of_recent_title(arrest_update, [0.95, 0.05, 0.0], recent_entries)
        is False
    )
