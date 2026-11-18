"""Computer vision (OpenCV smart crop) and GenAI background synthesis."""

from newsroom.infrastructure.vision.genai_image import (
    ImagenBackgroundGenerator,
    LocalAtmosphericBackgroundGenerator,
    create_image_generator,
)
from newsroom.infrastructure.vision.smart_crop import OpenCVSmartCropper

__all__ = [
    "ImagenBackgroundGenerator",
    "LocalAtmosphericBackgroundGenerator",
    "OpenCVSmartCropper",
    "create_image_generator",
]
