"""Unit tests for Cloudflare FLUX AI image gen, Gemini Vision auditor, regen fix & 48h dedup."""

import importlib.util
import json
from pathlib import Path
from typing import Any
from uuid import uuid4

import cv2
import httpx
import numpy as np

from newsroom.application.dto.agent_outputs import ArtDirectionPackage
from newsroom.application.dto.visual_cards import BaseCardPayload, BreakingNewsCardPayload
from newsroom.application.use_cases.publishing import EditorialPublishingUseCase
from newsroom.core.config import Settings
from newsroom.domain.enums import EventCategory, TemplateType, VisualTheme
from newsroom.infrastructure.ai.llm_clients import GeminiStructuredLLMClient
from newsroom.infrastructure.db.json_state_repository import JsonFilePostRepository
from newsroom.infrastructure.db.post_repository import InMemoryPostRepository
from newsroom.infrastructure.publishers.instagram import DryRunInstagramPublisher
from newsroom.infrastructure.publishers.telegram_bot import DryRunTelegramNotifier
from newsroom.infrastructure.vision import (
    CloudflareWorkersAIImageGenerator,
    CompositeImageGenerator,
    GeminiNewsPhotoAuditor,
    ImagenBackgroundGenerator,
    LocalAtmosphericBackgroundGenerator,
    derive_cloudflare_image_auth_token,
    strip_internal_prompt_tags,
)


def _sample_jpeg_bytes(width: int = 512, height: int = 512) -> bytes:
    img = np.full((height, width, 3), (40, 90, 180), dtype=np.uint8)
    ok, enc = cv2.imencode(".jpg", img)
    assert ok
    return enc.tobytes()


def test_topic_specific_backdrop_routing_matches_fire_housing_snow_health_and_court() -> None:
    gen = LocalAtmosphericBackgroundGenerator()

    fire = gen._pick_curated_backdrop(
        "[CATEGORY:ASAYIS] Aydınbaba Mahallesi'nde korkutan yangın itfaiye müdahale etti"
    )
    housing = gen._pick_curated_backdrop(
        "[CATEGORY:BELEDIYE] 3 bin 414 sosyal konutun kurası çekildi"
    )
    snow = gen._pick_curated_backdrop(
        "[CATEGORY:HAVA] Gaziantep'te kar yağışı başladı dondurucu soğuk"
    )
    health = gen._pick_curated_backdrop(
        "[CATEGORY:ASAYIS] Gaziantep'te salgın var acil servisler dolup taşıyor"
    )
    court = gen._pick_curated_backdrop("[CATEGORY:ASAYIS] Gaziantep Adliyesi'nde duruşma görüldü")

    assert fire is not None and fire.name == "yangin_1.jpg"
    assert housing is not None and housing.name == "konut_1.jpg"
    assert snow is not None and snow.name == "kar_1.jpg"
    assert health is not None and health.name == "saglik_1.jpg"
    assert court is not None and court.name == "asayis_2.jpg"


async def test_cloudflare_flux_generator_sends_derived_auth_and_resizes_jpeg(
    tmp_path: Path,
) -> None:
    captured_headers: dict[str, str] = {}
    captured_body: dict[str, Any] = {}
    sample_bytes = _sample_jpeg_bytes(640, 640)

    def _handler(request: httpx.Request) -> httpx.Response:
        captured_headers.update(dict(request.headers))
        captured_body.update(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, content=sample_bytes, headers={"content-type": "image/jpeg"})

    auth_token = derive_cloudflare_image_auth_token("123456:BOT_SECRET_TOKEN")
    gen = CloudflareWorkersAIImageGenerator(
        endpoint_url="https://worker.example.dev/generate-image",
        auth_token=auth_token,
        transport=httpx.MockTransport(_handler),
    )

    out_path = tmp_path / "flux_bg.jpg"
    saved = await gen.generate_background(
        "[CATEGORY:ASAYIS] [VARIANT:2] [SEED:4242] Firefighters battling an apartment fire at dusk "
        "in Gaziantep Turkey, dramatic 35mm photojournalism | Aydınbaba'da yangın",
        out_path,
    )

    assert saved == out_path and out_path.exists()
    assert captured_headers.get("x-newsroom-auth") == auth_token
    assert "[CATEGORY:" not in captured_body["prompt"]
    assert "Firefighters battling an apartment fire" in captured_body["prompt"]
    assert captured_body["steps"] == 4
    assert "seed" not in captured_body

    img = cv2.imread(str(out_path))
    assert img is not None
    assert img.shape[:2] == (900, 1080)


async def test_composite_generator_cascades_cloudflare_503_and_gemini_429_to_local(
    tmp_path: Path,
) -> None:
    cf_gen = CloudflareWorkersAIImageGenerator(
        endpoint_url="https://worker.example.dev/generate-image",
        auth_token="tok",
        transport=httpx.MockTransport(lambda _req: httpx.Response(503, json={"error": "no AI"})),
    )
    gemini_gen = ImagenBackgroundGenerator(
        api_key="test-key",
        transport=httpx.MockTransport(lambda _req: httpx.Response(429, json={"error": "quota"})),
    )
    composite = CompositeImageGenerator([cf_gen, gemini_gen])

    out = await composite.generate_background(
        "[CATEGORY:ASAYIS] Aydınbaba Mahallesi'nde korkutan yangın",
        tmp_path / "fallback_fire.jpg",
    )
    assert out.exists() and out.stat().st_size > 10_000
    assert gemini_gen._quota_exhausted is True


async def test_gemini_photo_auditor_rejects_rival_text_banner_and_accepts_clean_photo() -> None:
    sample_jpg = _sample_jpeg_bytes(400, 300)

    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "banner.jpg" in url or "clean.jpg" in url:
            return httpx.Response(200, content=sample_jpg, headers={"content-type": "image/jpeg"})
        body = json.loads(request.content.decode("utf-8"))
        prompt_txt = body["contents"][0]["parts"][1]["text"]
        usable = "sports match" in prompt_txt.lower()
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": json.dumps({"usable": usable, "reason": "test verdict"})}
                            ]
                        }
                    }
                ]
            },
        )

    auditor = GeminiNewsPhotoAuditor(
        api_key="test-key",
        transport=httpx.MockTransport(_handler),
    )
    assert (
        await auditor.is_clean_editorial_photo(
            "https://rival.example/banner.jpg",
            headline="Gaziantep'te Kar Yağışı",
        )
        is False
    )
    assert (
        await auditor.is_clean_editorial_photo(
            "https://news.example/clean.jpg",
            headline="Clean sports match photo",
        )
        is True
    )


class _RecordingRenderer:
    def __init__(self) -> None:
        self.payloads: list[BaseCardPayload] = []

    async def render_card(
        self,
        payload: BaseCardPayload,
        output_dir: Path,
        filename_prefix: str,
    ) -> list[Path]:
        self.payloads.append(payload)
        output_dir.mkdir(parents=True, exist_ok=True)
        out = output_dir / f"{filename_prefix}.png"
        out.write_bytes(b"PNG")
        return [out]


class _FailingLLMClient:
    async def generate_structured(self, **kwargs: Any) -> Any:
        raise RuntimeError("Simulated LLM validation error")


class _RecordingImageGen:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    async def generate_background(self, prompt: str, output_path: Path) -> Path:
        self.prompts.append(prompt)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(_sample_jpeg_bytes(320, 240))
        return output_path


async def test_regen_always_replaces_old_image_even_on_local_path_or_llm_fallback(
    tmp_path: Path,
) -> None:
    profile = Settings(active_profile="sahinbey").load_tenant_profile()
    repo = InMemoryPostRepository()
    reviewer = DryRunTelegramNotifier()
    publisher = DryRunInstagramPublisher()
    renderer = _RecordingRenderer()
    img_gen = _RecordingImageGen()

    workflow = EditorialPublishingUseCase(
        profile=profile,
        repository=repo,
        reviewer=reviewer,
        publisher=publisher,
        renderer=renderer,
        llm_client=_FailingLLMClient(),  # type: ignore[arg-type]
        image_generator=img_gen,
        regen_output_dir=tmp_path / "regen",
    )

    stored_card = BreakingNewsCardPayload(
        theme=VisualTheme.CRIMSON_ALERT,
        brand_name="ŞAHİNBEY SON DAKİKA",
        instagram_handle="@sahinbeysondakika",
        location_badge="GAZİANTEP / ŞAHİNBEY",
        kicker="SON DAKİKA",
        headline_white="GAZİANTEP'TE KAR YAĞIŞI",
        headline_accent="SOĞUK KAPIDA",
        subheadline="Sof Dağı beyaza büründü.",
        background_image="https://cdn.olaymedya.com/news/polluted_banner.jpg",
    ).model_dump(mode="json")

    out = await workflow.submit_post(
        cluster_id=uuid4(),
        title="Gaziantep'te Kar Yağışı Başladı",
        category=EventCategory.HAVA,
        template_type=TemplateType.BREAKING_NEWS,
        rendered_paths=[tmp_path / "v0.png"],
        caption="Gaziantep'te beklenen kar yağışı başladı.",
        urgency_score=8,
        template_payload={
            "theme": VisualTheme.CRIMSON_ALERT.value,
            "background_image": "https://cdn.olaymedya.com/news/polluted_banner.jpg",
            "card_payload": stored_card,
        },
    )

    # 1st regen (even with LLM failure!): MUST replace external rival banner inside card_payload!
    await workflow.handle_editor_action(out.post_id, "regen")
    assert len(img_gen.prompts) == 1
    rendered_v1 = renderer.payloads[-1]
    assert isinstance(rendered_v1, BreakingNewsCardPayload)
    assert "polluted_banner.jpg" not in rendered_v1.background_image
    assert "_v1.jpg" in rendered_v1.background_image

    # 2nd regen from v1 (which ALREADY has a local background path): MUST generate a brand-new v2!
    v1_post_id = workflow.last_regenerated_post_id
    assert v1_post_id is not None and v1_post_id != out.post_id
    await workflow.handle_editor_action(v1_post_id, "regen")
    assert len(img_gen.prompts) == 2
    rendered_v2 = renderer.payloads[-1]
    assert isinstance(rendered_v2, BreakingNewsCardPayload)
    assert "_v2.jpg" in rendered_v2.background_image


async def test_gemini_schema_validation_failover_recovers_with_fallback_model() -> None:
    calls: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        model_name = request.url.path.split("/models/")[1].split(":")[0]
        calls.append(model_name)
        if model_name == "gemini-3.5-flash-lite":
            # Simulate truncated/malformed dict that fails ArtDirectionPackage validation
            return httpx.Response(
                200,
                json={"candidates": [{"content": {"parts": [{"text": '{"icon": "bell"}'}]}}]},
            )
        valid = {
            "kicker": "SON DAKİKA",
            "headline_white": "AYDINBABA'DA",
            "headline_accent": "KORKUTAN YANGIN",
            "subheadline": "İtfaiye ekipleri alevleri kontrol altına aldı.",
            "summary_boxes": [
                {"icon": "flame", "highlight_title": "Yangın", "body_text": "Kısa sürede söndü."}
            ],
            "instagram_caption": "Aydınbaba'da çıkan yangın itfaiye tarafından söndürüldü.",
            "hashtags": ["#gaziantep", "#şahinbey"],
            "image_generation_prompt": (
                "Firefighters extinguishing flames in Gaziantep at dusk, no text"
            ),
        }
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": json.dumps(valid)}]}}]},
        )

    client = GeminiStructuredLLMClient(
        api_key="test-key",
        model="gemini-3.5-flash-lite",
        fallback_models=("gemini-3.7-flash",),
        retry_base_seconds=0.0,
        transport=httpx.MockTransport(_handler),
    )
    res = await client.generate_structured(
        system_prompt="test",
        user_prompt="yangın",
        response_model=ArtDirectionPackage,
    )
    assert calls == ["gemini-3.5-flash-lite", "gemini-3.7-flash"]
    assert res.model_name == "gemini-3.7-flash"
    assert res.parsed.headline_accent == "KORKUTAN YANGIN"


async def test_cross_run_48h_dedup_catches_rehashed_story_from_different_outlet(
    tmp_path: Path,
) -> None:
    repo = JsonFilePostRepository(tmp_path / "state.json")
    profile = Settings(active_profile="sahinbey").load_tenant_profile()
    wf = EditorialPublishingUseCase(
        profile=profile,
        repository=repo,
        reviewer=DryRunTelegramNotifier(),
        publisher=DryRunInstagramPublisher(),
    )
    await wf.submit_post(
        cluster_id=uuid4(),
        title="Şahinbey'de 3 Bin 414 Konutun Kura Sonucu Açıklandı",
        category=EventCategory.BELEDIYE,
        template_type=TemplateType.BREAKING_NEWS,
        rendered_paths=[tmp_path / "konut.png"],
        caption="Sosyal konut kurası çekildi.",
        urgency_score=7,
    )

    recent_titles = repo.get_recent_post_titles(hours=48)
    assert len(recent_titles) == 1

    runner_path = Path(__file__).resolve().parents[2] / "scripts" / "serverless_runner.py"
    spec = importlib.util.spec_from_file_location("serverless_runner_dedup", runner_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    recent_entries = [(t, mod._significant_title_tokens(t), [1.0, 0.0]) for t in recent_titles]
    assert (
        mod._is_duplicate_of_recent_title(
            "3 bin 414 sosyal konutun kurası çekildi - Gaziantep Sabah Gazetesi",
            [0.0, 1.0],  # Even with orthogonal dummy vectors, token + number matcher catches it!
            recent_entries,
        )
        is True
    )
    assert (
        mod._is_duplicate_of_recent_title(
            "Aydınbaba Mahallesi'nde korkutan ev yangını",
            [0.0, 1.0],
            recent_entries,
        )
        is False
    )
    # Calendar year `2026` alone with a generic word must NOT falsely collide unrelated stories
    year_entries = [
        (
            "6 Aralık 2026 Gaziantep elektrik kesintisi",
            mod._significant_title_tokens("6 Aralık 2026 Gaziantep elektrik kesintisi"),
            [1.0, 0.0],
        )
    ]
    assert (
        mod._is_duplicate_of_recent_title(
            "7 Aralık 2026 Gaziantep bütçe toplantısı",
            [0.0, 1.0],
            year_entries,
        )
        is False
    )


def test_strip_internal_prompt_tags_keeps_clean_english_scene_prompt() -> None:
    cleaned = strip_internal_prompt_tags(
        "[CATEGORY:ASAYIS] [VARIANT:1] [SEED:99] Dramatic 35mm news photo of Turkish firefighters "
        "battling an apartment fire at dusk, no text | Aydınbaba'da yangın"
    )
    assert cleaned.startswith("Dramatic 35mm news photo")
    assert "[CATEGORY:" not in cleaned
    assert "Aydınbaba" not in cleaned


async def test_gemini_image_generator_fails_over_across_image_models_and_resizes(
    tmp_path: Path,
) -> None:
    tried: list[str] = []
    sample_b64 = __import__("base64").b64encode(_sample_jpeg_bytes(640, 640)).decode("ascii")

    def _handler(request: httpx.Request) -> httpx.Response:
        model_name = request.url.path.split("/models/")[1].split(":")[0]
        tried.append(model_name)
        if model_name == "gemini-3.1-flash-image":
            return httpx.Response(503, json={"error": "overloaded"})
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"inlineData": {"mimeType": "image/jpeg", "data": sample_b64}}
                            ]
                        }
                    }
                ]
            },
        )

    gen = ImagenBackgroundGenerator(
        api_key="test-key",
        model="gemini-3.1-flash-image",
        transport=httpx.MockTransport(_handler),
    )
    out = tmp_path / "gemini_bg.jpg"
    saved = await gen.generate_background("Firefighters in Gaziantep, no text", out)
    assert saved == out and out.exists()
    assert tried == ["gemini-3.1-flash-image", "gemini-3.1-flash-lite-image"]
    img = cv2.imread(str(out))
    assert img is not None and img.shape[:2] == (900, 1080)
