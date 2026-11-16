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
