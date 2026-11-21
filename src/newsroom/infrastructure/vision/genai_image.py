"""GenAI fallback background synthesis (Gemini Image + fail-open local studio backdrop)."""

import base64
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np
import structlog

from newsroom.core.config import Settings
from newsroom.domain.interfaces.ai import ImageGeneratorPort

logger = structlog.get_logger(__name__)


class LocalAtmosphericBackgroundGenerator:
    """Generates a moody broadcast-studio gradient backdrop locally when API keys are absent."""

    def __init__(self, width: int = 1080, height: int = 900) -> None:
        self.width = width
        self.height = height

    async def generate_background(self, prompt: str, output_path: Path) -> Path:
        """Synthesize a clean dark cinematic newsroom backdrop and save as UTF-8 safe JPEG."""
        del prompt
        y_grad = np.linspace(0.0, 1.0, self.height, dtype=np.float32)[:, None]
        x_grad = np.linspace(0.0, 1.0, self.width, dtype=np.float32)[None, :]

        red_glow = np.exp(-(((x_grad - 0.72) ** 2) / 0.18 + ((y_grad - 0.30) ** 2) / 0.22))
        blue_glow = np.exp(-(((x_grad - 0.22) ** 2) / 0.22 + ((y_grad - 0.45) ** 2) / 0.25))

        b_ch = np.clip(24 + 58 * blue_glow + 12 * (1.0 - y_grad), 0, 255).astype(np.uint8)
        g_ch = np.clip(18 + 26 * blue_glow + 14 * red_glow, 0, 255).astype(np.uint8)
        r_ch = np.clip(20 + 115 * red_glow + 12 * (1.0 - y_grad), 0, 255).astype(np.uint8)

        canvas = cv2.merge([b_ch, g_ch, r_ch])
        output_path.parent.mkdir(parents=True, exist_ok=True)
        ok, encoded = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        if not ok:
            msg = "Failed to encode fallback atmospheric background"
            raise RuntimeError(msg)
        output_path.write_bytes(encoded.tobytes())
        return output_path


class ImagenBackgroundGenerator:
    """Gemini native image generation REST adapter with fail-open local fallback."""

    BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.1-flash-image",
        timeout_seconds: float = 45.0,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.timeout_seconds = timeout_seconds
        self._fallback = LocalAtmosphericBackgroundGenerator()

    async def generate_background(self, prompt: str, output_path: Path) -> Path:
        """Call Gemini image model using header auth; gracefully fall back on quota/tier errors."""
        url = f"{self.BASE_URL}/{self.model}:generateContent"
        headers = {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"responseModalities": ["IMAGE"]},
        }

        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                resp = await client.post(url, headers=headers, json=payload)
                resp.raise_for_status()
                data = resp.json()

            parts = data["candidates"][0]["content"]["parts"]
            for part in parts:
                inline = part.get("inlineData")
                if inline and inline.get("data"):
                    output_path.parent.mkdir(parents=True, exist_ok=True)
                    output_path.write_bytes(base64.b64decode(str(inline["data"])))
                    return output_path
        except (httpx.HTTPError, KeyError, IndexError) as exc:
            logger.warning(
                "vision.genai_background_fallback",
                model=self.model,
                error=str(exc),
            )

        return await self._fallback.generate_background(prompt, output_path)


def create_image_generator(settings: Settings) -> ImageGeneratorPort:
    """Return Gemini Image generator if GEMINI_API_KEY is configured, else local studio fallback."""
    key = settings.gemini_api_key.strip()
    if key and not key.startswith("your_"):
        return ImagenBackgroundGenerator(
            api_key=key,
            model=settings.gemini_image_model,
        )
    return LocalAtmosphericBackgroundGenerator()
