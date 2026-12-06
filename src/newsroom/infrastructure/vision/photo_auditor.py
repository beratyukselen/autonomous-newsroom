"""Multimodal Gemini Vision auditor rejecting rival newspaper banners and clickbait overlays."""

import base64
import json
from typing import Any, Protocol

import httpx
import structlog

from newsroom.core.config import Settings

logger = structlog.get_logger(__name__)

_MAX_IMAGE_BYTES = 4 * 1024 * 1024  # 4 MB cap for fast multimodal inspection

_VISION_AUDIT_PROMPT = (
    "You are an editorial photo quality gate for a local Turkish Instagram news page. "
    "Inspect this scraped news thumbnail for the headline: {headline!r}. "
    'Return ONLY valid JSON: {{"usable": true|false, "reason": "short English explanation"}}. '
    "Set usable=false if ANY of the following apply:\n"
    "1. Large overlaid headline text, breaking-news ribbons/banners (e.g. 'SON DAKİKA', "
    "'DİKKAT', 'FLAŞ', 'TIKLA İZLE'), or rival newspaper/TV logos and heavy graphic frames "
    "(e.g. 'GAZİANTEP POSTASI', 'OLAY MEDYA' banner).\n"
    "2. It is a graphic poster, social media quote card, flyer, screenshot, app icon, or "
    "placeholder logo instead of a real photograph.\n"
    "3. It is visibly corrupted, blurry placeholder art, or totally unrelated to the headline.\n"
    "Set usable=true if it is a clean real-world news photograph (a small unobtrusive corner "
    "watermark or normal background signs in real life are acceptable)."
)


class NewsPhotoAuditorPort(Protocol):
    """Port evaluating whether a scraped external news image is clean enough for card heroes."""

    async def is_clean_editorial_photo(self, image_url: str, *, headline: str) -> bool:
        """Return True if the image is a clean editorial photo, False if rival banner/polluted."""
        ...


class GeminiNewsPhotoAuditor:
    """Zero-cost Gemini Flash-Lite multimodal Vision gate filtering rival text-banner thumbnails."""

    BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.5-flash-lite",
        *,
        timeout_seconds: float = 12.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.timeout_seconds = timeout_seconds
        self._transport = transport

    async def is_clean_editorial_photo(self, image_url: str, *, headline: str) -> bool:
        """Download thumbnail and run fast Gemini Vision check; fails open on network errors."""
        if not image_url.startswith(("http://", "https://")):
            return True

        try:
            async with httpx.AsyncClient(
                timeout=self.timeout_seconds,
                follow_redirects=True,
                transport=self._transport,
            ) as client:
                img_resp = await client.get(
                    image_url,
                    headers={"User-Agent": "Mozilla/5.0 (compatible; AutonomousNewsroom/1.0)"},
                )
                if img_resp.status_code != 200:
                    return True
                raw_bytes = img_resp.content
                if not raw_bytes or len(raw_bytes) > _MAX_IMAGE_BYTES:
                    return True
                mime = img_resp.headers.get("content-type", "image/jpeg").split(";")[0].strip()
                if not mime.startswith("image/") or mime == "image/svg+xml":
                    return False

                b64 = base64.b64encode(raw_bytes).decode("ascii")
                url = f"{self.BASE_URL}/{self.model}:generateContent"
                payload: dict[str, Any] = {
                    "contents": [
                        {
                            "parts": [
                                {"inline_data": {"mime_type": mime, "data": b64}},
                                {"text": _VISION_AUDIT_PROMPT.format(headline=headline[:180])},
                            ]
                        }
                    ],
                    "generationConfig": {
                        "responseMimeType": "application/json",
                        "temperature": 0.0,
                    },
                }
                resp = await client.post(
                    url,
                    headers={
                        "x-goog-api-key": self.api_key,
                        "Content-Type": "application/json",
                    },
                    json=payload,
                )
                resp.raise_for_status()
                data = resp.json()

            parts = data["candidates"][0]["content"]["parts"]
            text = next(
                (str(p["text"]) for p in parts if "text" in p and not p.get("thought")),
                "",
            )
            parsed = json.loads(text)
            usable = bool(parsed.get("usable", True))
            reason = str(parsed.get("reason", ""))[:160]
            if not usable:
                logger.info(
                    "vision.photo_rejected_by_auditor",
                    url=image_url[:100],
                    reason=reason,
                )
            return usable
        except Exception as exc:
            logger.debug(
                "vision.photo_auditor_fail_open",
                url=image_url[:100],
                error=str(exc)[:160],
            )
            return True


def create_photo_auditor(settings: Settings) -> NewsPhotoAuditorPort | None:
    """Return Gemini Vision auditor when GEMINI_API_KEY is configured, else None."""
    key = settings.gemini_api_key.strip()
    if key and not key.startswith("your_"):
        return GeminiNewsPhotoAuditor(api_key=key, model=settings.gemini_model)
    return None
