"""Pydantic structured output contracts for the 3-Agent LangGraph Newsroom pipeline."""

import re

from pydantic import BaseModel, Field

from newsroom.application.dto.visual_cards import (
    BaseCardPayload,
    BreakingNewsCardPayload,
    ComparisonCardPayload,
    IconSummaryItem,
    MemorialCardPayload,
    QuoteVoicePayload,
    ViralCarouselPayload,
)
from newsroom.domain.content_safety import (
    sanitize_hashtags_for_instagram,
    sanitize_text_for_instagram,
)
from newsroom.domain.enums import EventCategory, TemplateType, VisualTheme

_TR_UPPER_MAP = str.maketrans(
    {"i": "İ", "ı": "I", "ğ": "Ğ", "ü": "Ü", "ş": "Ş", "ö": "Ö", "ç": "Ç"}
)


_TR_LOWER_MAP = str.maketrans(
    {"İ": "i", "I": "ı", "Ğ": "ğ", "Ü": "ü", "Ş": "ş", "Ö": "ö", "Ç": "ç"}
)
_HASHTAG_TOKEN_RE = re.compile(r"#[A-Za-zÇĞİÖŞÜçğıöşü0-9_]+")


def _tr_upper(text: str) -> str:
    return text.translate(_TR_UPPER_MAP).upper()


def _tr_lower(text: str) -> str:
    return text.translate(_TR_LOWER_MAP).lower()


class FactCheckSynthesis(BaseModel):
    """Agent 1 output: Multi-source verified summary, freshness check, and conflict detection."""

    verified_summary: str = Field(min_length=10)
    key_facts: list[str] = Field(min_length=1, max_length=6)
    source_count: int = Field(ge=1)
    confidence_score: float = Field(ge=0.0, le=1.0)
    has_conflict: bool = False
    conflict_notes: str | None = None
    is_stale_event: bool = False
    stale_reason: str | None = None
    is_meta_policy_blocked: bool = False
    meta_block_reason: str | None = None


class EditorialClassification(BaseModel):
    """Agent 2 output: Geo-NLP, category, urgency score, and template/theme decision."""

    category: EventCategory
    district: str = "Şahinbey"
    neighborhood: str | None = None
    urgency_score: int = Field(ge=1, le=10)
    recommended_template: TemplateType
    recommended_theme: VisualTheme
    is_sensitive_memorial: bool = False
    needs_ai_background: bool = False
    reasoning: str = Field(min_length=5)


class ArtDirectionPackage(BaseModel):
    """Agent 3 output: Complete visual card copy, icons, caption, and fallback image prompt."""

    kicker: str = Field(default="SON DAKİKA", max_length=32)
    headline_white: str = Field(min_length=3, max_length=64)
    headline_accent: str = Field(min_length=3, max_length=64)
    subheadline: str = Field(min_length=5, max_length=220)
    summary_boxes: list[IconSummaryItem] = Field(default_factory=list, max_length=3)
    detail_paragraphs: list[str] = Field(default_factory=list, max_length=5)
    image_generation_prompt: str | None = None
    instagram_caption: str = Field(min_length=10)
    hashtags: list[str] = Field(default_factory=list, max_length=12)

    def full_caption_with_hashtags(self) -> str:
        """Render final Instagram caption with exactly one deduplicated trailing hashtag block.

        Strips any trailing hashtag-only lines the LLM may have placed inside `instagram_caption`
        and merges them with `self.hashtags` so captions never render duplicate hashtag sections.
        """
        lines = self.instagram_caption.strip().splitlines()
        extracted_inline_tags: list[str] = []
        while lines:
            tail = lines[-1].strip()
            if not tail:
                lines.pop()
                continue
            tokens = tail.split()
            if tokens and all(tok.startswith("#") for tok in tokens):
                extracted_inline_tags.extend(_HASHTAG_TOKEN_RE.findall(tail))
                lines.pop()
                continue
            break

        clean_body = "\n".join(lines).strip() or self.instagram_caption.strip()

        merged_tags: list[str] = []
        seen_keys: set[str] = set()
        for raw_tag in [*self.hashtags, *extracted_inline_tags]:
            cleaned_tag = raw_tag.strip()
            if not cleaned_tag:
                continue
            formatted = cleaned_tag if cleaned_tag.startswith("#") else f"#{cleaned_tag}"
            key = _tr_lower(formatted)
            if key not in seen_keys:
                seen_keys.add(key)
                merged_tags.append(formatted)
            if len(merged_tags) >= 10:
                break

        safe_tags, _ = sanitize_hashtags_for_instagram(merged_tags)
        if not safe_tags:
            return clean_body
        return f"{clean_body}\n\n{' '.join(safe_tags)}"

    def to_card_payload(
        self,
        classification: EditorialClassification,
        background_image: str,
        brand_name: str = "ŞAHİNBEY SON DAKİKA",
        instagram_handle: str = "@sahinbeysondakika",
    ) -> BaseCardPayload:
        """Convert agent art direction into a concrete 1080x1350 renderer DTO."""
        district_upper = _tr_upper(classification.district.strip())
        if district_upper == "TÜRKİYE":
            location = "TÜRKİYE / SON DAKİKA"
        elif classification.neighborhood:
            location = f"{district_upper} / {_tr_upper(classification.neighborhood)}"
        elif district_upper == "GAZİANTEP":
            location = "GAZİANTEP / SON DAKİKA"
        else:
            location = f"GAZİANTEP / {district_upper}"

        # Safety invariant: Noir Memorial ('BAŞIMIZ SAĞ OLSUN') is ONLY for VEFAT_TAZIYE
        if classification.category == EventCategory.VEFAT_TAZIYE and (
            classification.is_sensitive_memorial
            or classification.recommended_template == TemplateType.MEMORIAL_CARD
        ):
            return MemorialCardPayload(
                brand_name=brand_name,
                instagram_handle=instagram_handle,
                location_badge=location,
                header_badge="BAŞIMIZ SAĞ OLSUN",
                person_name=self.headline_white,
                person_subtitle=self.headline_accent,
                message_body=self.subheadline,
                funeral_info=(self.detail_paragraphs[0] if self.detail_paragraphs else None),
            )

        if classification.recommended_template == TemplateType.VIRAL_CAROUSEL:
            cleaned_paras = [
                p.strip()
                for p in self.detail_paragraphs
                if p.strip() and not p.strip().startswith("#") and not p.strip().startswith("📰")
            ][:3]
            paragraphs = cleaned_paras or [self.subheadline]
            return ViralCarouselPayload(
                theme=classification.recommended_theme,
                brand_name=brand_name,
                instagram_handle=instagram_handle,
                location_badge=location,
                cover_image=background_image,
                hook_headline=f"{self.headline_white} {self.headline_accent}".strip(),
                hook_subheadline=self.kicker,
                detail_lead=self.subheadline,
                detail_paragraphs=paragraphs,
            )

        if classification.recommended_template == TemplateType.QUOTE_VOICE:
            cleaned_quote = self.subheadline.strip().strip("\"“”'«»").strip()
            return QuoteVoicePayload(
                theme=classification.recommended_theme,
                brand_name=brand_name,
                instagram_handle=instagram_handle,
                location_badge=location,
                badge_label=self.kicker,
                quote_text=cleaned_quote or self.subheadline.strip(),
                speaker_name=self.headline_white,
                speaker_role=self.headline_accent,
                background_image=background_image,
            )

        return BreakingNewsCardPayload(
            theme=classification.recommended_theme,
            brand_name=brand_name,
            instagram_handle=instagram_handle,
            location_badge=location,
            kicker=self.kicker,
            headline_white=self.headline_white,
            headline_accent=self.headline_accent,
            subheadline=self.subheadline,
            background_image=background_image,
            summary_items=self.summary_boxes,
        )


def sanitize_card_payload_for_instagram(
    payload: BaseCardPayload,
) -> tuple[BaseCardPayload, tuple[str, ...]]:
    """Deep-sanitize all OCR-visible text fields on a 1080x1350 card DTO before rendering."""
    applied: list[str] = []

    def _clean(value: str, *, max_len: int | None = None) -> str:
        res = sanitize_text_for_instagram(value)
        for item in res.replacements:
            if item not in applied:
                applied.append(item)
        out = res.text
        if max_len is not None and len(out) > max_len:
            out = out[:max_len].rstrip()
        return out

    if isinstance(payload, BreakingNewsCardPayload):
        clean_items = [
            IconSummaryItem(
                icon=item.icon,
                highlight_title=_clean(item.highlight_title, max_len=28),
                body_text=_clean(item.body_text, max_len=95),
            )
            for item in payload.summary_items
        ]
        updated = payload.model_copy(
            update={
                "kicker": _clean(payload.kicker, max_len=36),
                "headline_white": _clean(payload.headline_white, max_len=64),
                "headline_accent": _clean(payload.headline_accent, max_len=64),
                "subheadline": (
                    _clean(payload.subheadline, max_len=220) if payload.subheadline else None
                ),
                "summary_items": clean_items,
            }
        )
        return updated, tuple(applied)

    if isinstance(payload, ViralCarouselPayload):
        updated_vc = payload.model_copy(
            update={
                "hook_headline": _clean(payload.hook_headline, max_len=96),
                "hook_subheadline": _clean(payload.hook_subheadline, max_len=140),
                "detail_lead": _clean(payload.detail_lead, max_len=240),
                "detail_paragraphs": [_clean(p, max_len=480) for p in payload.detail_paragraphs],
            }
        )
        return updated_vc, tuple(applied)

    if isinstance(payload, QuoteVoicePayload):
        updated_q = payload.model_copy(
            update={
                "badge_label": _clean(payload.badge_label, max_len=40),
                "quote_text": _clean(payload.quote_text, max_len=240),
            }
        )
        return updated_q, tuple(applied)

    if isinstance(payload, ComparisonCardPayload):
        updated_c = payload.model_copy(
            update={
                "kicker": _clean(payload.kicker, max_len=40),
                "headline_white": _clean(payload.headline_white, max_len=64),
                "headline_accent": _clean(payload.headline_accent, max_len=64),
            }
        )
        return updated_c, tuple(applied)

    if isinstance(payload, MemorialCardPayload):
        updated_m = payload.model_copy(
            update={
                "message_body": _clean(payload.message_body, max_len=220),
            }
        )
        return updated_m, tuple(applied)

    return payload, ()
