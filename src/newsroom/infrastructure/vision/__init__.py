"""Computer vision (OpenCV smart crop, Gemini Vision auditor) and GenAI background synthesis."""

from newsroom.infrastructure.vision.genai_image import (
    CloudflareWorkersAIImageGenerator,
    CompositeImageGenerator,
    ImagenBackgroundGenerator,
    LocalAtmosphericBackgroundGenerator,
    create_image_generator,
    derive_cloudflare_image_auth_token,
    extract_prompt_seed,
    strip_internal_prompt_tags,
)
from newsroom.infrastructure.vision.photo_auditor import (
    GeminiNewsPhotoAuditor,
    NewsPhotoAuditorPort,
    create_photo_auditor,
)
from newsroom.infrastructure.vision.smart_crop import OpenCVSmartCropper

__all__ = [
    "CloudflareWorkersAIImageGenerator",
    "CompositeImageGenerator",
    "GeminiNewsPhotoAuditor",
    "ImagenBackgroundGenerator",
    "LocalAtmosphericBackgroundGenerator",
    "NewsPhotoAuditorPort",
    "OpenCVSmartCropper",
    "create_image_generator",
    "create_photo_auditor",
    "derive_cloudflare_image_auth_token",
    "extract_prompt_seed",
    "strip_internal_prompt_tags",
]
