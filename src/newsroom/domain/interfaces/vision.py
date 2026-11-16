"""Port interface and value objects for Computer Vision smart auto-cropping."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

FocusStrategy = Literal["face", "saliency", "center"]


@dataclass(frozen=True, slots=True)
class CropResult:
    """Metadata and output path produced by smart auto-cropping."""

    output_path: Path
    focus_x: int
    focus_y: int
    strategy: FocusStrategy
    crop_box: tuple[int, int, int, int]  # (x0, y0, width, height)


class SmartCropperPort(Protocol):
    """Hexagonal port for aspect-aware smart image cropping."""

    def crop_to_size(
        self,
        source_path: Path,
        output_path: Path,
        target_width: int,
        target_height: int,
    ) -> CropResult:
        """Crop source image around its primary subject and resize to target dimensions."""
        ...
