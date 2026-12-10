"""Structured LLM adapters (Gemini, OpenAI) and Turkish-aware deterministic mock client."""

import asyncio
import json
import re
import time
from collections.abc import Sequence
from typing import Any

import httpx
import structlog
from pydantic import BaseModel, ValidationError

from newsroom.application.dto.agent_outputs import (
    ArtDirectionPackage,
    EditorialClassification,
    FactCheckSynthesis,
)
from newsroom.application.dto.visual_cards import IconSummaryItem
from newsroom.core.config import Settings
from newsroom.domain.enums import EventCategory, TemplateType, VisualTheme
from newsroom.domain.interfaces.ai import LLMCallResult, StructuredLLMClientPort
from newsroom.domain.rules import infer_initial_category
from newsroom.infrastructure.ai.geo_filter import tr_lower
from newsroom.infrastructure.scrapers.http_client import tr_upper

logger = structlog.get_logger(__name__)


def _extract_json_block(raw_text: str) -> str:
    """Extract the final non-schema JSON object from raw LLM output (handles fences & echoes)."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, re.DOTALL)
    candidate = fence_match.group(1) if fence_match else cleaned

    decoder = json.JSONDecoder()
    objects: list[tuple[dict[str, Any], str]] = []
    idx = 0
    while idx < len(candidate):
        brace_pos = candidate.find("{", idx)
        if brace_pos == -1:
            break
        try:
            parsed_obj, end_pos = decoder.raw_decode(candidate, brace_pos)
            if isinstance(parsed_obj, dict):
                objects.append((parsed_obj, candidate[brace_pos:end_pos]))
            idx = end_pos
        except json.JSONDecodeError:
            idx = brace_pos + 1

    if objects:
        # Filter out echoed JSON schemas (`$defs`, `properties` + `type`, or `description` +
        # `required` / `title` schema headers) and prefer the final real data object.
        non_schema = [
            (obj, raw)
            for obj, raw in objects
            if "$defs" not in obj
            and not ("properties" in obj and ("type" in obj or "required" in obj))
            and not ("description" in obj and "title" in obj and "properties" in obj)
        ]
        pool = non_schema or objects
        return pool[-1][1]
    return candidate


class GeminiStructuredLLMClient:
    """Async Google Gemini adapter enforcing JSON output with automatic model failover."""

    BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.7-flash",
        *,
        fallback_models: Sequence[str] = (
            "gemini-3.8-flash",
            "gemini-3.5-flash",
            "gemini-3.5-flash-lite",
        ),
        timeout_seconds: float = 25.0,
        max_retries: int = 1,
        retry_base_seconds: float = 1.5,
        rate_limit_base_seconds: float = 4.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.fallback_models = tuple(
            m.strip() for m in fallback_models if m.strip() and m.strip() != model
        )
        self._model_order: list[str] = [self.model, *self.fallback_models]
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.retry_base_seconds = retry_base_seconds
        self.rate_limit_base_seconds = rate_limit_base_seconds
        self._transport = transport

    async def generate_structured[T: BaseModel](
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
    ) -> LLMCallResult[T]:
        schema_json = json.dumps(response_model.model_json_schema(), ensure_ascii=False)
        full_system = (
            f"{system_prompt}\n\n"
            f"Yanıtını SADECE aşağıdaki JSON şemasına %100 uygun GERÇEK VERİ JSON nesnesi "
            f"olarak üret (ASLA JSON şema tanımının kendisini veya `properties`/`description` "
            f"alanlarını geri döndürme):\n"
            f"{schema_json}"
        )
        headers = {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": full_system}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": 0.2,
                "responseMimeType": "application/json",
            },
        }

        candidate_models = list(self._model_order)
        t0 = time.perf_counter()
        data: dict[str, Any] | None = None
        parsed: T | None = None
        used_model = candidate_models[0]
        last_exc: Exception | None = None

        async with httpx.AsyncClient(
            timeout=self.timeout_seconds,
            transport=self._transport,
        ) as client:
            for model_idx, active_model in enumerate(candidate_models):
                url = f"{self.BASE_URL}/{active_model}:generateContent"
                for attempt in range(1, self.max_retries + 1):
                    try:
                        resp = await client.post(url, headers=headers, json=payload)
                        if resp.status_code in {429, 500, 503}:
                            last_exc = httpx.HTTPStatusError(
                                f"Transient {resp.status_code} on {active_model}",
                                request=resp.request,
                                response=resp,
                            )
                            if attempt < self.max_retries:
                                if resp.status_code == 429:
                                    retry_after = resp.headers.get("retry-after")
                                    delay = (
                                        float(retry_after)
                                        if retry_after and retry_after.isdigit()
                                        else self.rate_limit_base_seconds * attempt
                                    )
                                else:
                                    delay = self.retry_base_seconds * attempt
                                if delay > 0:
                                    await asyncio.sleep(delay)
                                continue
                            # Exhausted retries on current model -> failover to next model if any
                            if model_idx + 1 < len(candidate_models):
                                logger.warning(
                                    "llm.gemini_model_failover",
                                    failed_model=active_model,
                                    next_model=candidate_models[model_idx + 1],
                                    status_code=resp.status_code,
                                )
                            break
                        if resp.status_code == 404 and model_idx + 1 < len(candidate_models):
                            last_exc = httpx.HTTPStatusError(
                                f"Model not found (404) on {active_model}",
                                request=resp.request,
                                response=resp,
                            )
                            logger.warning(
                                "llm.gemini_model_failover",
                                failed_model=active_model,
                                next_model=candidate_models[model_idx + 1],
                                status_code=404,
                            )
                            break
                        resp.raise_for_status()
                        candidate_data = resp.json()
                        parts = candidate_data["candidates"][0]["content"]["parts"]
                        text_parts = [
                            str(p["text"]) for p in parts if "text" in p and not p.get("thought")
                        ]
                        raw_text = text_parts[-1] if text_parts else str(parts[0].get("text", ""))
                        parsed = response_model.model_validate_json(_extract_json_block(raw_text))
                        data = candidate_data
                        used_model = active_model
                        # Sticky promotion: keep healthy fallback first for subsequent agents
                        if used_model != self._model_order[0]:
                            self._model_order = [
                                used_model,
                                *[m for m in self._model_order if m != used_model],
                            ]
                        break
                    except (httpx.HTTPError, ValidationError, KeyError, IndexError) as exc:
                        last_exc = exc
                        if isinstance(exc, ValidationError) and model_idx + 1 < len(
                            candidate_models
                        ):
                            logger.warning(
                                "llm.gemini_schema_failover",
                                failed_model=active_model,
                                next_model=candidate_models[model_idx + 1],
                                error=str(exc)[:200],
                            )
                            break
                        if attempt < self.max_retries and self.retry_base_seconds > 0:
                            await asyncio.sleep(self.retry_base_seconds * attempt)
                if data is not None and parsed is not None:
                    break

        if data is None or parsed is None:
            tried = ", ".join(candidate_models)
            msg = f"Gemini request failed across models [{tried}]: {last_exc}"
            raise RuntimeError(msg) from last_exc

        latency_ms = (time.perf_counter() - t0) * 1000.0
        usage = data.get("usageMetadata", {})
        return LLMCallResult(
            parsed=parsed,
            model_name=used_model,
            prompt_tokens=int(usage.get("promptTokenCount", 0)),
            completion_tokens=int(usage.get("candidatesTokenCount", 0)),
            latency_ms=latency_ms,
        )


class OpenAIStructuredLLMClient:
    """Async OpenAI Chat Completions JSON adapter validated via Pydantic v2."""

    ENDPOINT = "https://api.openai.com/v1/chat/completions"

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        timeout_seconds: float = 30.0,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.timeout_seconds = timeout_seconds

    async def generate_structured[T: BaseModel](
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
    ) -> LLMCallResult[T]:
        schema_json = json.dumps(response_model.model_json_schema(), ensure_ascii=False)
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": 0.2,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "system",
                    "content": (
                        f"{system_prompt}\n\n"
                        f"SADECE şu JSON şemasına uygun JSON döndür:\n{schema_json}"
                    ),
                },
                {"role": "user", "content": user_prompt},
            ],
        }

        t0 = time.perf_counter()
        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            resp = await client.post(self.ENDPOINT, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        raw_text = str(data["choices"][0]["message"]["content"])
        parsed = response_model.model_validate_json(_extract_json_block(raw_text))
        usage = data.get("usage", {})
        return LLMCallResult(
            parsed=parsed,
            model_name=self.model,
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            latency_ms=latency_ms,
        )


class DeterministicMockLLMClient:
    """Zero-cost offline Turkish mock LLM enabling full end-to-end LangGraph execution."""

    MODEL_NAME = "mock-newsroom-llm-v1"

    async def generate_structured[T: BaseModel](
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
    ) -> LLMCallResult[T]:
        del system_prompt
        t0 = time.perf_counter()

        if response_model is FactCheckSynthesis:
            obj: BaseModel = self._mock_fact_check(user_prompt)
        elif response_model is EditorialClassification:
            obj = self._mock_classification(user_prompt)
        elif response_model is ArtDirectionPackage:
            obj = self._mock_art_direction(user_prompt)
        else:
            msg = f"DeterministicMockLLMClient does not support {response_model.__name__}"
            raise ValueError(msg)

        validated = response_model.model_validate(obj.model_dump())
        latency_ms = (time.perf_counter() - t0) * 1000.0
        prompt_tokens = max(20, len(user_prompt) // 4)
        completion_tokens = max(30, len(validated.model_dump_json()) // 4)
        return LLMCallResult(
            parsed=validated,
            model_name=self.MODEL_NAME,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=latency_ms,
        )

    @staticmethod
    def _extract_field(prompt: str, prefix: str, default: str) -> str:
        match = re.search(rf"^{re.escape(prefix)}\s*(.+)$", prompt, re.MULTILINE)
        return match.group(1).strip() if match else default

    def _mock_fact_check(self, prompt: str) -> FactCheckSynthesis:
        title = self._extract_field(prompt, "ANA_BASLIK:", "Şahinbey'de son dakika gelişmesi")
        source_count_str = self._extract_field(prompt, "KAYNAK_SAYISI:", "1")
        source_count = max(1, int(source_count_str) if source_count_str.isdigit() else 1)

        # Pull clean sentences from prompt body
        body_match = re.search(r"HABER_METINLERI:\s*(.+)$", prompt, re.DOTALL)
        body = body_match.group(1).strip() if body_match else title
        sentences = [
            re.sub(r"\s+", " ", s).strip()
            for s in re.split(r"(?<=[.!?])\s+", body)
            if len(s.strip()) >= 20
        ]
        summary = " ".join(sentences[:2]) if sentences else f"{title}. Ekipler bölgede çalışıyor."
        facts = sentences[:3] if sentences else [f"{title} hakkında resmi inceleme sürüyor."]
        confidence = min(0.98, 0.72 + 0.10 * source_count)

        return FactCheckSynthesis(
            verified_summary=summary[:420],
            key_facts=[f[:180] for f in facts],
            source_count=source_count,
            confidence_score=confidence,
            has_conflict=False,
        )

    def _mock_classification(self, prompt: str) -> EditorialClassification:
        title = self._extract_field(prompt, "ANA_BASLIK:", "Gaziantep gelişmesi")
        district = self._extract_field(prompt, "ILCE:", "Şahinbey")
        nh_raw = self._extract_field(prompt, "MAHALLE:", "")
        neighborhood = nh_raw if nh_raw and nh_raw.lower() != "none" else None
        has_photo = self._extract_field(prompt, "GERCEK_FOTOGRAF_VAR:", "False").lower() == "true"

        category = infer_initial_category(title, prompt)
        lower = tr_lower(prompt)

        is_memorial = category == EventCategory.VEFAT_TAZIYE
        if is_memorial:
            template = TemplateType.MEMORIAL_CARD
            theme = VisualTheme.NOIR_MEMORIAL
            urgency = 8
        elif category in {EventCategory.SU_KESINTISI, EventCategory.HAVA}:
            template = TemplateType.BREAKING_NEWS
            theme = VisualTheme.OCEAN_CIVIC
            urgency = 8
        elif category == EventCategory.ASAYIS:
            urgency = 9 if any(k in lower for k in ("gözaltı", "silahlı", "cinayet")) else 8
            template = TemplateType.VIRAL_CAROUSEL if urgency >= 9 else TemplateType.BREAKING_NEWS
            theme = VisualTheme.CRIMSON_ALERT
        elif category == EventCategory.BELEDIYE:
            template = TemplateType.BREAKING_NEWS
            theme = VisualTheme.EMERALD_GOOD
            urgency = 6
        else:
            template = TemplateType.BREAKING_NEWS
            theme = VisualTheme.CRIMSON_ALERT
            urgency = 7

        if any(k in lower for k in ("reklam", "tanıtım bülteni", "sponsorlu")):
            urgency = 2

        return EditorialClassification(
            category=category,
            district=district,
            neighborhood=neighborhood,
            urgency_score=urgency,
            recommended_template=template,
            recommended_theme=theme,
            is_sensitive_memorial=is_memorial,
            needs_ai_background=not has_photo and not is_memorial,
            reasoning=f"Mock sınıflandırıcı: {category.value} kategorisi, aciliyet {urgency}/10.",
        )

    def _mock_art_direction(self, prompt: str) -> ArtDirectionPackage:
        title = self._extract_field(prompt, "ANA_BASLIK:", "Şahinbey'de Önemli Gelişme")
        summary = self._extract_field(
            prompt,
            "DOGRULANMIS_OZET:",
            "Gaziantep Şahinbey ilçesinde ekiplerin çalışmaları sürüyor.",
        )
        district = self._extract_field(prompt, "ILCE:", "Şahinbey")
        nh_raw = self._extract_field(prompt, "MAHALLE:", "")
        neighborhood = nh_raw if nh_raw and nh_raw.lower() != "none" else None
        needs_ai_bg = self._extract_field(prompt, "AI_ARKAPLAN_GEREKLI:", "False").lower() == "true"

        words = title.split()
        split_at = max(1, len(words) // 2)
        hl_white = tr_upper(" ".join(words[:split_at]))[:58] or "GAZİANTEP'TE"
        hl_accent = tr_upper(" ".join(words[split_at:]))[:58] or "SON DAKİKA!"

        loc_tag = neighborhood or district
        summary_boxes = [
            IconSummaryItem(
                icon="pin",
                highlight_title=f"{loc_tag} Bölgesi",
                body_text="Gelişme Şahinbey yerel kaynakları tarafından doğrulandı.",
            ),
            IconSummaryItem(
                icon="bell",
                highlight_title="Anlık Takip",
                body_text="Resmi makamların açıklamaları geldikçe paylaşılacaktır.",
            ),
            IconSummaryItem(
                icon="info",
                highlight_title="Çoklu Kaynak",
                body_text="Haber detayları yerel basın akışlarından sentezlendi.",
            ),
        ]

        ai_prompt = (
            f"Editorial documentary photojournalism scene in Gaziantep Turkey, "
            f"cinematic moody lighting, ultra-realistic, no text, no watermarks, "
            f"topic: {title}"
            if needs_ai_bg
            else None
        )

        hashtags = ["#şahinbey", "#gaziantep", "#şahinbeysondakika", "#gaziantepsondakika"]
        if neighborhood:
            slug = tr_lower(neighborhood).replace(" ", "")
            hashtags.append(f"#{slug}")

        return ArtDirectionPackage(
            kicker="SON DAKİKA",
            headline_white=hl_white,
            headline_accent=hl_accent,
            subheadline=summary[:200],
            summary_boxes=summary_boxes,
            detail_paragraphs=[
                summary,
                f"Gaziantep {district} bölgesindeki gelişmeleri anlık olarak takip etmeye "
                f"devam ediyoruz.",
            ],
            image_generation_prompt=ai_prompt,
            instagram_caption=f"🚨 SON DAKİKA | {title}\n\n{summary}",
            hashtags=hashtags,
        )


def _is_real_key(value: str) -> bool:
    cleaned = value.strip()
    return bool(cleaned) and not cleaned.startswith("your_")


def create_llm_client(settings: Settings) -> StructuredLLMClientPort:
    """Select Gemini, OpenAI, or offline DeterministicMockLLMClient from settings."""
    if _is_real_key(settings.gemini_api_key):
        return GeminiStructuredLLMClient(
            api_key=settings.gemini_api_key,
            model=settings.gemini_model,
            fallback_models=settings.gemini_fallback_model_list(),
        )
    if _is_real_key(settings.openai_api_key):
        return OpenAIStructuredLLMClient(api_key=settings.openai_api_key)
    return DeterministicMockLLMClient()
