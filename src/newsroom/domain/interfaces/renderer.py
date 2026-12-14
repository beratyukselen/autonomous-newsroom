"""Port interface for programmatic visual card rendering."""

from pathlib import Path
from typing import Protocol

from newsroom.application.dto.visual_cards import BaseCardPayload


class CardRendererPort(Protocol):
    """Hexagonal port for rendering a card payload into one or more 1080x1350 PNG slides."""

    async def render_card(
        self,
        payload: BaseCardPayload,
        output_dir: Path,
        filename_prefix: str,
    ) -> list[Path]:
        """Render single or multi-slide carousel PNGs and return their file paths."""
        ...


class StoryRendererPort(Protocol):
    """Hexagonal port for rendering a 1080x1920 (9:16) Instagram Story reshare frame."""

    async def render_story_reshare(
        self,
        *,
        post_image: Path | str,
        output_path: Path,
        instagram_handle: str,
        brand_name: str,
        location_badge: str | None = None,
        slide_count: int = 1,
        logo_path: str = "assets/logo.jpg",
        cta_primary: str | None = None,
        cta_secondary: str | None = None,
        footer_chip: str | None = None,
    ) -> Path:
        """Render a 1080x1920 Story PNG wrapping a published feed card."""
        ...
