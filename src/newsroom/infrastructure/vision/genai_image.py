"""GenAI background synthesis (Cloudflare Workers AI FLUX, Gemini Image & topic-matched studio)."""

import base64
import hashlib
import re
from collections.abc import Sequence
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
_SEED_TAG_RE = re.compile(r"\[SEED:(\d+)\]")
_INTERNAL_TAGS_RE = re.compile(r"\[(?:CATEGORY|VARIANT|SEED):[^\]]+\]\s*")

# High-specificity topic cues take precedence over broad category tags so e.g. a fire
# story classified under ASAYIS NEVER gets a courthouse photo, and housing NEVER gets a highway.
_TOPIC_SPECIFIC_BACKDROPS: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (
        (
            "yangın",
            "alev",
            "itfaiye",
            "duman",
            "yanıyor",
            "küle dön",
            "firefighter",
            "flames",
            "burning",
            "apartment fire",
            "house fire",
        ),
        ("yangin_1.jpg", "asayis_1.jpg"),
    ),
    (
        (
            "kar yağ",
            "karlı",
            "lapa lapa",
            "buzlanma",
            "dondurucu",
            "tipi",
            "soğuk hava",
            "sof dağı",
            "snowfall",
            "snow",
            "blizzard",
            "freezing",
        ),
        ("kar_1.jpg", "hava_1.jpg"),
    ),
    (
        (
            "sosyal konut",
            "konut",
            "toki",
            "kura çek",
            "kurası",
            "kat kura",
            "kentsel dönüşüm",
            "apartman",
            "daire",
            "ev sahibi",
            "social housing",
            "residential",
            "housing",
        ),
        ("konut_1.jpg", "belediye_1.jpg"),
    ),
    (
        (
            "salgın",
            "hastane",
            "acil servis",
            "aciller",
            "ambulans",
            "sağlık",
            "doktor",
            "yaralı",
            "zehirlen",
            "hospital",
            "ambulance",
            "emergency room",
        ),
        ("saglik_1.jpg", "belediye_1.jpg"),
    ),
    (
        (
            "adliye",
            "mahkeme",
            "hakim",
            "savcı",
            "duruşma",
            "cezaevi",
            "hapis ceza",
            "dava",
            "courthouse",
            "courtroom",
            "verdict",
        ),
        ("asayis_2.jpg", "asayis_1.jpg"),
    ),
)

_BACKDROP_MAP: dict[str, tuple[str, ...]] = {
    "ASAYIS": ("asayis_1.jpg", "yangin_1.jpg"),
    "SU_KESINTISI": ("su_kesintisi_1.jpg", "belediye_1.jpg"),
    "ELEKTRIK": ("elektrik_1.jpg", "belediye_1.jpg"),
    "TRAFIK": ("trafik_1.jpg", "asayis_1.jpg"),
    "SPOR": ("spor_1.jpg", "belediye_1.jpg"),
    "HAVA": ("hava_1.jpg", "kar_1.jpg"),
    "BELEDIYE": ("belediye_1.jpg", "konut_1.jpg"),
    "EKONOMI": ("belediye_1.jpg", "konut_1.jpg"),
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
            "gasp",
            "kavga",
            "saldırı",
            "police",
            "crime",
        ),
    ),
    ("SPOR", ("gaziantep fk", "futbol", "maç", "stadyum", "süper lig", "spor", "stadium")),
    ("HAVA", ("yağmur", "sağanak", "fırtına", "dolu", "meteoroloji", "deprem", "storm")),
)


def derive_cloudflare_image_auth_token(
    bot_token: str,
    *,
    explicit_secret: str = "",
) -> str:
    """Derive auth header value matching `cloudflare/telegram_webhook.js` `/generate-image`."""
    cleaned_explicit = explicit_secret.strip()
    if cleaned_explicit and not cleaned_explicit.startswith("your_"):
        return cleaned_explicit
    cleaned_bot = bot_token.strip()
    if cleaned_bot and not cleaned_bot.startswith("your_"):
        return hashlib.sha256(f"newsroom-ai-image:{cleaned_bot}".encode()).hexdigest()
    return ""


def strip_internal_prompt_tags(prompt: str) -> str:
    """Remove `[CATEGORY:...]`, `[VARIANT:...]`, `[SEED:...]` metadata before AI image calls."""
    cleaned = _INTERNAL_TAGS_RE.sub("", prompt).strip()
    # If prompt carries a `| Turkish headline` suffix used for fallback keyword routing,
    # keep the rich English art-direction half before `|` when it is substantial.
    if " | " in cleaned:
        before_pipe = cleaned.split(" | ", 1)[0].strip()
        if len(before_pipe) >= 40:
            cleaned = before_pipe
    if "no text" not in cleaned.lower():
        cleaned = f"{cleaned}. Photorealistic 35mm documentary news photography, no text, no logos."
    return cleaned[:950]


def extract_prompt_seed(prompt: str) -> int:
    """Derive a deterministic-yet-variant-aware positive seed for FLUX diffusion models."""
    seed_match = _SEED_TAG_RE.search(prompt)
    if seed_match:
        return int(seed_match.group(1)) % 2_147_483_647
    digest = hashlib.sha256(prompt.encode("utf-8")).digest()
    base = int.from_bytes(digest[:4], "big") % 1_000_000
    var_match = _VARIANT_TAG_RE.search(prompt)
    if var_match:
        base += int(var_match.group(1)) * 7_919
    return max(1, base)


def _fit_image_bytes_to_jpeg(
    raw_bytes: bytes,
    output_path: Path,
    *,
    width: int = 1080,
    height: int = 900,
) -> Path:
    """Decode arbitrary JPEG/PNG bytes and center-fit to exact hero canvas dimensions."""
    decoded = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if decoded is None:
        msg = "Failed to decode generated image bytes"
        raise ValueError(msg)
    h, w = decoded.shape[:2]
    scale = max(width / w, height / h)
    nw, nh = round(w * scale), round(h * scale)
    resized = cv2.resize(decoded, (nw, nh), interpolation=cv2.INTER_AREA)
    x0 = max(0, (nw - width) // 2)
    y0 = max(0, (nh - height) // 2)
    cropped = resized[y0 : y0 + height, x0 : x0 + width]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".jpg", cropped, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        msg = "Failed to encode resized AI background JPEG"
        raise RuntimeError(msg)
    output_path.write_bytes(encoded.tobytes())
    return output_path


def _default_backdrops_dir() -> Path:
    """Locate `assets/backdrops` relative to current working directory or repository root."""
    cwd_candidate = Path("assets/backdrops")
    if cwd_candidate.is_dir():
        return cwd_candidate
    repo_candidate = Path(__file__).resolve().parents[4] / "assets" / "backdrops"
    return repo_candidate


class LocalAtmosphericBackgroundGenerator:
    """Selects topic-matched copyright-free Gaziantep editorial backdrops with gradient fallback."""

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

        lowered = prompt.lower()
        candidates: list[str] = []

        # 1. High-specificity topic cues override broad category defaults
        for cues, files in _TOPIC_SPECIFIC_BACKDROPS:
            if any(cue in lowered for cue in cues):
                candidates = list(files)
                break

        # 2. Fall back to explicit `[CATEGORY:...]` tag or broad keyword inference
        if not candidates:
            cat_match = _CATEGORY_TAG_RE.search(prompt)
            category = cat_match.group(1) if cat_match else ""
            if not category:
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
        idx = int(var_match.group(1)) % len(existing) if var_match else 0
        return existing[idx]

    async def generate_background(self, prompt: str, output_path: Path) -> Path:
        """Render a thematic copyright-free Gaziantep editorial backdrop JPEG."""
        chosen = self._pick_curated_backdrop(prompt)
        if chosen is not None:
            try:
                out = _fit_image_bytes_to_jpeg(
                    chosen.read_bytes(),
                    output_path,
                    width=self.width,
                    height=self.height,
                )
                logger.info(
                    "vision.curated_backdrop_selected",
                    backdrop=chosen.name,
                    output=str(out),
                )
                return out
            except (OSError, ValueError, RuntimeError):
                pass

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


class CloudflareWorkersAIImageGenerator:
    """$0/month Cloudflare Workers AI (`@cf/black-forest-labs/flux-1-schnell`) image adapter."""

    def __init__(
        self,
        endpoint_url: str,
        auth_token: str,
        *,
        steps: int = 4,
        timeout_seconds: float = 35.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.endpoint_url = endpoint_url.strip()
        self.auth_token = auth_token.strip()
        self.steps = steps
        self.timeout_seconds = timeout_seconds
        self._transport = transport

    async def try_generate(self, prompt: str, output_path: Path) -> Path | None:
        """Request a bespoke FLUX.1-schnell photograph; return Path or None on failure."""
        clean_prompt = strip_internal_prompt_tags(prompt)
        headers = {
            "X-Newsroom-Auth": self.auth_token,
            "Content-Type": "application/json",
        }
        # Cloudflare Workers AI `@cf/black-forest-labs/flux-1-schnell` rejects extra keys like
        # `seed` (error 5006), so only send supported `prompt` and `steps` fields.
        payload: dict[str, Any] = {
            "prompt": clean_prompt,
            "steps": self.steps,
        }
        try:
            async with httpx.AsyncClient(
                timeout=self.timeout_seconds,
                transport=self._transport,
            ) as client:
                resp = await client.post(self.endpoint_url, headers=headers, json=payload)
                resp.raise_for_status()
                content_type = resp.headers.get("content-type", "")
                if "application/json" in content_type:
                    data = resp.json()
                    raw_b64 = str(data.get("image") or "")
                    if not raw_b64:
                        return None
                    raw_bytes = base64.b64decode(raw_b64)
                else:
                    raw_bytes = resp.content
            saved = _fit_image_bytes_to_jpeg(raw_bytes, output_path)
            logger.info(
                "vision.cloudflare_flux_generated",
                output=str(saved),
                prompt_preview=clean_prompt[:90],
            )
            return saved
        except (httpx.HTTPError, ValueError, RuntimeError) as exc:
            logger.warning(
                "vision.cloudflare_flux_fallback",
                endpoint=self.endpoint_url,
                error=str(exc)[:200],
            )
            return None

    async def generate_background(self, prompt: str, output_path: Path) -> Path:
        """Generate via Cloudflare FLUX or fall back to local curated studio backdrop."""
        generated = await self.try_generate(prompt, output_path)
        if generated is not None:
            return generated
        return await LocalAtmosphericBackgroundGenerator().generate_background(prompt, output_path)


class ImagenBackgroundGenerator:
    """Gemini native image generation REST adapter with model failover & local fallback."""

    BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"
    DEFAULT_FALLBACK_MODELS: tuple[str, ...] = (
        "gemini-3.1-flash-lite-image",
        "gemini-2.5-flash-image",
    )

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.1-flash-image",
        timeout_seconds: float = 45.0,
        transport: httpx.AsyncBaseTransport | None = None,
        fallback_models: Sequence[str] | None = None,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.timeout_seconds = timeout_seconds
        self._transport = transport
        fb = self.DEFAULT_FALLBACK_MODELS if fallback_models is None else tuple(fallback_models)
        self._models: list[str] = [
            model,
            *[m for m in fb if m and m != model],
        ]
        self._quota_exhausted = False
        self._fallback = LocalAtmosphericBackgroundGenerator()

    async def try_generate(self, prompt: str, output_path: Path) -> Path | None:
        """Call Gemini image models with failover; returns None if all fail or quota is 0."""
        if self._quota_exhausted:
            return None

        clean_prompt = strip_internal_prompt_tags(prompt)
        headers = {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "contents": [{"parts": [{"text": clean_prompt}]}],
            "generationConfig": {"responseModalities": ["IMAGE"]},
        }

        all_429 = True
        async with httpx.AsyncClient(
            timeout=self.timeout_seconds,
            transport=self._transport,
        ) as client:
            for active_model in self._models:
                url = f"{self.BASE_URL}/{active_model}:generateContent"
                try:
                    resp = await client.post(url, headers=headers, json=payload)
                    if resp.status_code != 429:
                        all_429 = False
                    resp.raise_for_status()
                    data = resp.json()

                    parts = data["candidates"][0]["content"]["parts"]
                    for part in parts:
                        inline = part.get("inlineData")
                        if inline and inline.get("data"):
                            raw_bytes = base64.b64decode(str(inline["data"]))
                            saved = _fit_image_bytes_to_jpeg(raw_bytes, output_path)
                            logger.info(
                                "vision.gemini_image_generated",
                                model=active_model,
                                output=str(saved),
                            )
                            return saved
                except (httpx.HTTPError, KeyError, IndexError, ValueError, RuntimeError) as exc:
                    logger.warning(
                        "vision.genai_background_fallback",
                        model=active_model,
                        error=str(exc)[:200],
                    )
        if all_429:
            self._quota_exhausted = True
        return None

    async def generate_background(self, prompt: str, output_path: Path) -> Path:
        """Call Gemini image model; gracefully fall back to curated studio backdrop on error."""
        generated = await self.try_generate(prompt, output_path)
        if generated is not None:
            return generated
        return await self._fallback.generate_background(prompt, output_path)


class CompositeImageGenerator:
    """Cascades across live AI image providers (Gemini Image -> optional CF) with local fallback."""

    def __init__(
        self,
        providers: Sequence[CloudflareWorkersAIImageGenerator | ImagenBackgroundGenerator],
        *,
        fallback: LocalAtmosphericBackgroundGenerator | None = None,
    ) -> None:
        self.providers = list(providers)
        self.fallback = fallback or LocalAtmosphericBackgroundGenerator()

    async def generate_background(self, prompt: str, output_path: Path) -> Path:
        """Try each remote AI provider in order before falling back to local curated library."""
        for provider in self.providers:
            result = await provider.try_generate(prompt, output_path)
            if result is not None:
                return result
        return await self.fallback.generate_background(prompt, output_path)


def create_image_generator(settings: Settings) -> ImageGeneratorPort:
    """Build cascading AI image generator: Gemini Image (Primary) -> optional CF -> Local studio."""
    providers: list[CloudflareWorkersAIImageGenerator | ImagenBackgroundGenerator] = []

    gemini_key = settings.gemini_api_key.strip()
    if gemini_key and not gemini_key.startswith("your_"):
        providers.append(
            ImagenBackgroundGenerator(
                api_key=gemini_key,
                model=settings.gemini_image_model,
            )
        )

    cf_url = settings.cloudflare_image_url.strip()
    cf_auth = derive_cloudflare_image_auth_token(
        settings.telegram_bot_token,
        explicit_secret=settings.cloudflare_image_secret,
    )
    if cf_url and cf_auth:
        providers.append(CloudflareWorkersAIImageGenerator(endpoint_url=cf_url, auth_token=cf_auth))

    if not providers:
        return LocalAtmosphericBackgroundGenerator()
    if len(providers) == 1:
        return providers[0]
    return CompositeImageGenerator(providers)
