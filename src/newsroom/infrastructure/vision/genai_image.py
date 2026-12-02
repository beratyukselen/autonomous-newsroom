"""GenAI fallback background synthesis (Gemini Image + fail-open local studio backdrop)."""

import base64
import hashlib
import re
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np
import structlog

from newsroom.core.config import Settings
from newsroom.domain.interfaces.ai import ImageGeneratorPort

logger = structlog.get_logger(__name__)

_CATEGORY_TAG_RE = re.compile(r"\[CATEGORY:([A-Z_]+)\]")
_VARIANT_TAG_RE = re.compile(r"\[VARIANT:(\d+)\]")

_BACKDROP_MAP: dict[str, tuple[str, ...]] = {
    "ASAYIS": ("asayis_1.jpg", "asayis_2.jpg"),
    "SU_KESINTISI": ("su_kesintisi_1.jpg", "belediye_1.jpg"),
    "ELEKTRIK": ("elektrik_1.jpg", "belediye_1.jpg"),
    "TRAFIK": ("trafik_1.jpg", "asayis_1.jpg"),
    "SPOR": ("spor_1.jpg", "belediye_1.jpg"),
    "HAVA": ("hava_1.jpg", "belediye_1.jpg"),
    "BELEDIYE": ("belediye_1.jpg", "trafik_1.jpg"),
    "EKONOMI": ("belediye_1.jpg", "trafik_1.jpg"),
    "VATANDAS_IHBAR": ("belediye_1.jpg", "asayis_1.jpg"),
}

_KEYWORD_TO_CATEGORY: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("SU_KESINTISI", ("su kesinti", "su arıza", "gaski", "isale", "water", "pipe", "valve")),
    ("ELEKTRIK", ("elektrik", "toroslar", "edaş", "trafo", "power", "grid", "blackout")),
    ("TRAFIK", ("trafik", "kaza", "kavşak", "çarpış", "devril", "otoyol", "traffic", "highway")),
    (
        "ASAYIS",
        (
            "cinayet",
            "polis",
            "gözaltı",
            "tutuk",
            "yakala",
            "operasyon",
            "silah",
            "bıçak",
            "yangın",
            "gasp",
            "kavga",
            "saldırı",
            "adliye",
            "mahkeme",
            "police",
            "crime",
            "court",
        ),
    ),
    ("SPOR", ("gaziantep fk", "futbol", "maç", "stadyum", "süper lig", "spor", "stadium")),
    ("HAVA", ("yağmur", "sağanak", "fırtına", "dolu", "kar", "meteoroloji", "deprem", "storm")),
)


def _default_backdrops_dir() -> Path:
    """Locate `assets/backdrops` relative to current working directory or repository root."""
    cwd_candidate = Path("assets/backdrops")
    if cwd_candidate.is_dir():
        return cwd_candidate
    repo_candidate = Path(__file__).resolve().parents[4] / "assets" / "backdrops"
    return repo_candidate


class LocalAtmosphericBackgroundGenerator:
    """Selects curated copyright-free Gaziantep editorial photo backdrops with gradient fallback."""

    def __init__(
        self,
        width: int = 1080,
        height: int = 900,
        backdrops_dir: Path | None = None,
    ) -> None:
        self.width = width
        self.height = height
        self.backdrops_dir = (
            backdrops_dir if backdrops_dir is not None else _default_backdrops_dir()
        )

    def _pick_curated_backdrop(self, prompt: str) -> Path | None:
        if not self.backdrops_dir.is_dir():
            return None

        cat_match = _CATEGORY_TAG_RE.search(prompt)
        category = cat_match.group(1) if cat_match else ""
        if not category:
            lowered = prompt.lower()
            for inferred_cat, cues in _KEYWORD_TO_CATEGORY:
                if any(cue in lowered for cue in cues):
                    category = inferred_cat
                    break

        candidates = list(_BACKDROP_MAP.get(category, ("belediye_1.jpg", "asayis_1.jpg")))
        existing = [
            self.backdrops_dir / name
            for name in candidates
            if (self.backdrops_dir / name).is_file()
        ]
        if not existing:
            existing = sorted(self.backdrops_dir.glob("*.jpg"))
        if not existing:
            return None

        var_match = _VARIANT_TAG_RE.search(prompt)
        if var_match:
            idx = int(var_match.group(1)) % len(existing)
        else:
            digest = hashlib.sha256(prompt.encode("utf-8")).digest()
            idx = digest[0] % len(existing)
        return existing[idx]

    async def generate_background(self, prompt: str, output_path: Path) -> Path:
        """Render a thematic copyright-free Gaziantep editorial backdrop JPEG."""
        chosen = self._pick_curated_backdrop(prompt)
        if chosen is not None:
            raw = cv2.imdecode(np.frombuffer(chosen.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
            if raw is not None:
                h, w = raw.shape[:2]
                scale = max(self.width / w, self.height / h)
                nw, nh = round(w * scale), round(h * scale)
                resized = cv2.resize(raw, (nw, nh), interpolation=cv2.INTER_AREA)
                x0 = max(0, (nw - self.width) // 2)
                y0 = max(0, (nh - self.height) // 2)
                cropped = resized[y0 : y0 + self.height, x0 : x0 + self.width]
                output_path.parent.mkdir(parents=True, exist_ok=True)
                ok, encoded = cv2.imencode(".jpg", cropped, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                if ok:
                    output_path.write_bytes(encoded.tobytes())
                    logger.info(
                        "vision.curated_backdrop_selected",
                        backdrop=chosen.name,
                        output=str(output_path),
                    )
                    return output_path

        # Fallback: moody studio gradient if curated photo library is unavailable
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
