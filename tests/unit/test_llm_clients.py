"""Unit tests for LLM clients, Langfuse fail-open tracer, and GenAI fallback backgrounds."""

from pathlib import Path

import cv2
import httpx
import numpy as np
import pytest

from newsroom.application.dto import (
    ArtDirectionPackage,
    EditorialClassification,
    FactCheckSynthesis,
)
from newsroom.core.config import Settings
from newsroom.domain.enums import TemplateType, VisualTheme
from newsroom.infrastructure.ai.langfuse_tracer import LangfuseHttpTracer
from newsroom.infrastructure.ai.llm_clients import (
    DeterministicMockLLMClient,
    GeminiStructuredLLMClient,
    OpenAIStructuredLLMClient,
    _extract_json_block,
    create_llm_client,
)
from newsroom.infrastructure.vision import (
    ImagenBackgroundGenerator,
    LocalAtmosphericBackgroundGenerator,
    create_image_generator,
)


async def test_mock_llm_client_handles_all_three_agent_schemas() -> None:
    client = DeterministicMockLLMClient()

    fc_res = await client.generate_structured(
        system_prompt="Fact checker",
        user_prompt=(
            "ANA_BASLIK: Şahinbey Karataş'ta fabrika yangını\n"
            "KAYNAK_SAYISI: 2\n"
            "HABER_METINLERI: Karataş'ta depo bölümünde yangın çıktı. "
            "İtfaiye ekipleri 12 araçla alevleri söndürdü."
        ),
        response_model=FactCheckSynthesis,
    )
    assert fc_res.parsed.source_count == 2
    assert fc_res.parsed.confidence_score > 0.85

    cls_res = await client.generate_structured(
        system_prompt="Classifier",
        user_prompt=(
            "ANA_BASLIK: Şahintepe'de gece yarısı silahlı gözaltı\n"
            "ILCE: Şahinbey\n"
            "MAHALLE: Şahintepe\n"
            "GERCEK_FOTOGRAF_VAR: False"
        ),
        response_model=EditorialClassification,
    )
    assert cls_res.parsed.recommended_template == TemplateType.VIRAL_CAROUSEL
    assert cls_res.parsed.needs_ai_background is True

    art_res = await client.generate_structured(
        system_prompt="Art Director",
        user_prompt=(
            "ANA_BASLIK: Şahintepe'de Gece Yarısı Operasyon\n"
            "DOGRULANMIS_OZET: Polis ekipleri 2 şüpheliyi gözaltına aldı.\n"
            "ILCE: Şahinbey\n"
            "MAHALLE: Şahintepe\n"
            "AI_ARKAPLAN_GEREKLI: True"
        ),
        response_model=ArtDirectionPackage,
    )
    assert art_res.parsed.image_generation_prompt is not None
    assert "#şahintepe" in art_res.parsed.hashtags


def test_factories_select_cloud_or_local_adapters_from_settings() -> None:
    offline = Settings(
        gemini_api_key="your_gemini_api_key_here",
        openai_api_key="",
        cloudflare_image_url="",
        cloudflare_image_secret="",
    )
    assert isinstance(create_llm_client(offline), DeterministicMockLLMClient)
    assert isinstance(create_image_generator(offline), LocalAtmosphericBackgroundGenerator)

    gemini = Settings(
        gemini_api_key="AIzaSyLiveKey999",
        openai_api_key="",
        cloudflare_image_url="",
        cloudflare_image_secret="",
    )
    assert isinstance(create_llm_client(gemini), GeminiStructuredLLMClient)
    assert isinstance(create_image_generator(gemini), ImagenBackgroundGenerator)

    openai = Settings(
        gemini_api_key="",
        openai_api_key="sk-live-key-999",
        cloudflare_image_url="",
        cloudflare_image_secret="",
    )
    assert isinstance(create_llm_client(openai), OpenAIStructuredLLMClient)


async def test_langfuse_tracer_records_spans_and_fails_open() -> None:
    tracer = LangfuseHttpTracer(public_key="pk-lf-local", secret_key="sk-lf-local")
    assert tracer.is_remote_enabled is False

    trace_id = tracer.start_trace("newsroom_editorial", {"cluster_id": "c-1"})
    await tracer.record_generation(
        trace_id=trace_id,
        agent_name="fact_checker",
        model_name="mock-v1",
        input_preview="test input",
        output_preview="test output",
        prompt_tokens=120,
        completion_tokens=85,
        latency_ms=4.5,
    )
    assert len(tracer.recorded_spans) == 1
    assert tracer.recorded_spans[0].agent_name == "fact_checker"


async def test_local_atmospheric_background_generator_produces_valid_jpeg(
    tmp_path: Path,
) -> None:
    gen = LocalAtmosphericBackgroundGenerator(width=1080, height=900)
    out = await gen.generate_background("Gaziantep night news scene", tmp_path / "bg.jpg")
    assert out.exists()
    img = cv2.imdecode(np.frombuffer(out.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    assert img is not None
    assert img.shape == (900, 1080, 3)


async def test_mock_classifier_protects_condolence_news_with_noir_theme() -> None:
    client = DeterministicMockLLMClient()
    cls_res = await client.generate_structured(
        system_prompt="Classifier",
        user_prompt="ANA_BASLIK: Emekli öğretmen vefat etti\nILCE: Şahinbey\nMAHALLE: None",
        response_model=EditorialClassification,
    )
    assert cls_res.parsed.is_sensitive_memorial is True
    assert cls_res.parsed.recommended_theme == VisualTheme.NOIR_MEMORIAL
    assert cls_res.parsed.recommended_template == TemplateType.MEMORIAL_CARD


def test_extract_json_block_picks_final_valid_object_when_schema_echoed() -> None:
    raw = 'Schema: {"type": "object"}\nResult:\n```json\n{"ok": true, "count": 2}\n```'
    assert _extract_json_block(raw) == '{"ok": true, "count": 2}'

    multi = '{"echo": 1}\nSome note\n{"final": "answer"}'
    assert _extract_json_block(multi) == '{"final": "answer"}'


async def test_gemini_client_auto_failover_from_503_to_fallback_model() -> None:
    called_models: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("x-goog-api-key") == "test-gemini-key"
        assert "test-gemini-key" not in str(request.url)
        model_segment = request.url.path.split("/models/")[1].split(":")[0]
        called_models.append(model_segment)

        if model_segment == "gemini-3.8-flash":
            return httpx.Response(503, json={"error": {"message": "overloaded"}})
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": (
                                        '{"verified_summary": "Şahinbey belediyesi yeni parkı '
                                        'hizmete açtı.", "key_facts": ["Park açıldı"], '
                                        '"source_count": 2, "confidence_score": 0.91, '
                                        '"has_conflict": false, "conflict_notes": null}'
                                    )
                                }
                            ]
                        }
                    }
                ],
                "usageMetadata": {"promptTokenCount": 50, "candidatesTokenCount": 30},
            },
        )

    client = GeminiStructuredLLMClient(
        api_key="test-gemini-key",
        model="gemini-3.8-flash",
        fallback_models=("gemini-3.5-flash",),
        max_retries=2,
        retry_base_seconds=0.0,
        rate_limit_base_seconds=0.0,
        transport=httpx.MockTransport(handler),
    )
    res = await client.generate_structured(
        system_prompt="Fact checker",
        user_prompt="Test",
        response_model=FactCheckSynthesis,
    )

    assert called_models == ["gemini-3.8-flash", "gemini-3.8-flash", "gemini-3.5-flash"]
    assert res.model_name == "gemini-3.5-flash"
    assert res.parsed.source_count == 2

    # Sticky promotion: 2nd call MUST skip broken primary and hit healthy fallback directly
    res2 = await client.generate_structured(
        system_prompt="Fact checker",
        user_prompt="Test 2",
        response_model=FactCheckSynthesis,
    )
    assert res2.model_name == "gemini-3.5-flash"
    assert called_models == [
        "gemini-3.8-flash",
        "gemini-3.8-flash",
        "gemini-3.5-flash",
        "gemini-3.5-flash",
    ]


async def test_gemini_client_raises_when_primary_and_fallback_both_429() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": {"message": "rate limited"}})

    client = GeminiStructuredLLMClient(
        api_key="test-gemini-key",
        model="gemini-3.8-flash",
        fallback_models=("gemini-3.5-flash",),
        max_retries=1,
        retry_base_seconds=0.0,
        rate_limit_base_seconds=0.0,
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(RuntimeError, match=r"gemini-3\.8-flash, gemini-3\.5-flash"):
        await client.generate_structured(
            system_prompt="Fact checker",
            user_prompt="Test",
            response_model=FactCheckSynthesis,
        )
