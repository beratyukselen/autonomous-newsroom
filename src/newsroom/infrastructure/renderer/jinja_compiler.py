"""Jinja2 template registry and multi-slide HTML compiler."""

import base64
import mimetypes
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, select_autoescape

from newsroom.application.dto.visual_cards import (
    BaseCardPayload,
    MorningBriefPayload,
    UtilityOutagePayload,
    ViralCarouselPayload,
)
from newsroom.domain.enums import TemplateType

DEFAULT_TEMPLATE_MAP: dict[TemplateType, str] = {
    TemplateType.BREAKING_NEWS: "breaking_news.html",
    TemplateType.VIRAL_CAROUSEL: "viral_carousel.html",
    TemplateType.PHARMACY_DUTY: "pharmacy_duty.html",
    TemplateType.POWER_OUTAGE: "power_outage.html",
    TemplateType.COMPARISON_CARD: "comparison_card.html",
    TemplateType.QUOTE_VOICE: "quote_voice.html",
    TemplateType.MEMORIAL_CARD: "memorial_card.html",
}


class JinjaSlideCompiler:
    """Compiles strongly-typed card DTO payloads into 1080x1350 HTML slides."""

    def __init__(self, templates_dir: Path | str = Path("templates")) -> None:
        self.templates_dir = Path(templates_dir).resolve()
        self._registry: dict[TemplateType, str] = dict(DEFAULT_TEMPLATE_MAP)
        self._env = Environment(
            loader=FileSystemLoader(str(self.templates_dir)),
            autoescape=select_autoescape(["html", "xml"]),
            trim_blocks=True,
            lstrip_blocks=True,
        )
        self._env.filters["media_src"] = self._resolve_media_src

    def register_template(self, template_type: TemplateType, template_filename: str) -> None:
        """Register or override a template file for a given TemplateType."""
        self._registry[template_type] = template_filename

    def _resolve_media_src(self, value: str | None) -> str:
        """Convert local image paths to inline base64 data URIs; keep remote URLs intact."""
        if not value:
            return ""
        if value.startswith(("http://", "https://", "data:")):
            return value

        candidate = Path(value)
        if not candidate.is_absolute():
            in_templates = self.templates_dir / candidate
            candidate = in_templates if in_templates.exists() else candidate.resolve()

        if not candidate.exists():
            msg = f"Local media asset not found: {value} (resolved: {candidate})"
            raise FileNotFoundError(msg)

        mime_type, _ = mimetypes.guess_type(candidate.name)
        resolved_mime = mime_type or "image/jpeg"
        encoded = base64.b64encode(candidate.read_bytes()).decode("ascii")
        return f"data:{resolved_mime};base64,{encoded}"

    def _render_template(self, template_name: str, context: dict[str, Any]) -> str:
        template = self._env.get_template(template_name)
        return template.render(**context)

    def compile_slides(self, payload: BaseCardPayload) -> list[str]:
        """Compile a card payload into one or more HTML slide documents."""
        template_name = self._registry.get(payload.template_type)
        if template_name is None:
            msg = f"No HTML template registered for {payload.template_type}"
            raise KeyError(msg)

        base_ctx: dict[str, Any] = {
            "card": payload,
            "palette": payload.palette,
        }

        if isinstance(payload, ViralCarouselPayload):
            cover_html = self._render_template(
                template_name,
                {
                    **base_ctx,
                    "slide_mode": "cover",
                    "slide_number": 1,
                    "total_slides": 2,
                },
            )
            detail_html = self._render_template(
                template_name,
                {
                    **base_ctx,
                    "slide_mode": "detail",
                    "slide_number": 2,
                    "total_slides": 2,
                },
            )
            return [cover_html, detail_html]

        if isinstance(payload, UtilityOutagePayload):
            pages = payload.paginate_outages(max_per_slide=4)
            total = len(pages)
            return [
                self._render_template(
                    template_name,
                    {
                        **base_ctx,
                        "page_outages": page_items,
                        "slide_number": idx,
                        "total_slides": total,
                        "is_continuation": idx > 1,
                    },
                )
                for idx, page_items in enumerate(pages, start=1)
            ]

        single_html = self._render_template(
            template_name,
            {
                **base_ctx,
                "slide_number": 1,
                "total_slides": 1,
            },
        )
        return [single_html]

    def compile_story_reshare(
        self,
        *,
        post_image: Path | str,
        instagram_handle: str,
        brand_name: str,
        location_badge: str | None = None,
        slide_count: int = 1,
        logo_path: str = "assets/logo.jpg",
        cta_primary: str | None = None,
        cta_secondary: str | None = None,
        footer_chip: str | None = None,
    ) -> str:
        """Compile a 1080x1920 (9:16) native-style Instagram Story reshare frame HTML."""
        handle_clean = instagram_handle.strip().lstrip("@") or "sahinbeysondakika"
        return self._render_template(
            "story_reshare.html",
            {
                "post_image": str(post_image),
                "instagram_handle": instagram_handle,
                "handle_clean": handle_clean,
                "brand_name": brand_name,
                "location_badge": location_badge,
                "slide_count": max(1, slide_count),
                "logo_path": logo_path,
                "cta_primary": cta_primary,
                "cta_secondary": cta_secondary,
                "footer_chip": footer_chip,
            },
        )

    def compile_morning_brief_story(self, payload: MorningBriefPayload) -> str:
        """Compile a 1080x1920 (9:16) Gaziantep daily morning briefing Story HTML."""
        return self._render_template("morning_brief_story.html", {"brief": payload})
