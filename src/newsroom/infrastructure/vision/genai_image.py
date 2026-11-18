"""GenAI fallback background synthesis (Google Imagen 3 + offline atmospheric studio backdrop)."""

import base64
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np

from newsroom.core.config import Settings
from newsroom.domain.interfaces.ai import ImageGeneratorPort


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

        # Deep navy-obsidian studio backdrop with subtle warm crimson newsroom glow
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
    """Google Imagen 3 REST adapter for generating text-free cinematic news backdrops."""

    ENDPOINT = (
        "https://generativelanguage.googleapis.com/v1beta/models/imagen-3.0-generate-002:predict"
    )

    def __init__(self, api_key: str, timeout_seconds: float = 45.0) -> None:
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds

    async def generate_background(self, prompt: str, output_path: Path) -> Path:
        payload: dict[str, Any] = {
            "instances": [{"prompt": prompt}],
            "parameters": {"sampleCount": 1, "aspectRatio": "4:3"},
        }
        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            resp = await client.post(
                self.ENDPOINT,
                params={"key": self.api_key},
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()

        b64_img = str(data["predictions"][0]["bytesBase64Encoded"])
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(base64.b64decode(b64_img))
        return output_path


def create_image_generator(settings: Settings) -> ImageGeneratorPort:
    """Return Imagen 3 generator if GEMINI_API_KEY is configured, else local studio fallback."""
    key = settings.gemini_api_key.strip()
    if key and not key.startswith("your_"):
        return ImagenBackgroundGenerator(api_key=key)
    return LocalAtmosphericBackgroundGenerator()
