"""Pydantic structured output contracts for the 3-Agent LangGraph Newsroom pipeline."""

from pydantic import BaseModel, Field

from newsroom.application.dto.visual_cards import (
    BaseCardPayload,
    BreakingNewsCardPayload,
    IconSummaryItem,
    MemorialCardPayload,
    QuoteVoicePayload,
    ViralCarouselPayload,
)
from newsroom.domain.enums import EventCategory, TemplateType, VisualTheme

_TR_UPPER_MAP = str.maketrans(
    {"i": "İ", "ı": "I", "ğ": "Ğ", "ü": "Ü", "ş": "Ş", "ö": "Ö", "ç": "Ç"}
)


def _tr_upper(text: str) -> str:
    return text.translate(_TR_UPPER_MAP).upper()


class FactCheckSynthesis(BaseModel):
    """Agent 1 output: Multi-source verified summary and conflict detection."""

    verified_summary: str = Field(min_length=10)
    key_facts: list[str] = Field(min_length=1, max_length=5)
    source_count: int = Field(ge=1)
    confidence_score: float = Field(ge=0.0, le=1.0)
    has_conflict: bool = False
    conflict_notes: str | None = None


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
        """Render final Instagram caption appended with space-separated hashtags."""
        if not self.hashtags:
            return self.instagram_caption.strip()
        tags = " ".join(tag if tag.startswith("#") else f"#{tag}" for tag in self.hashtags)
        return f"{self.instagram_caption.strip()}\n\n{tags}"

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

        # Safety invariant: sensitive/memorial events ALWAYS use respectful Noir Memorial card
        if (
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
            return QuoteVoicePayload(
                theme=classification.recommended_theme,
                brand_name=brand_name,
                instagram_handle=instagram_handle,
                location_badge=location,
                badge_label=self.kicker,
                quote_text=self.subheadline,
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
