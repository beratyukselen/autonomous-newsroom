"""Multi-provider text embedding adapters (Gemini, OpenAI, and Turkish n-gram fallback)."""

import hashlib
import math
import re
from typing import Any

import httpx

from newsroom.core.config import Settings
from newsroom.domain.interfaces.ai import EmbeddingProviderPort
from newsroom.infrastructure.ai.geo_filter import tr_lower

TOKEN_RE = re.compile(r"[a-zçğıöşü0-9]+")


def l2_normalize(vector: list[float]) -> list[float]:
    """Return L2 unit-normalized copy of `vector`."""
    norm = math.sqrt(sum(v * v for v in vector))
    if norm <= 1e-12:
        return list(vector)
    return [v / norm for v in vector]


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity in [-1.0, 1.0] between two equal-length vectors."""
    if len(vec_a) != len(vec_b):
        msg = f"Vector dimension mismatch: {len(vec_a)} != {len(vec_b)}"
        raise ValueError(msg)
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a <= 1e-12 or norm_b <= 1e-12:
        return 0.0
    return max(-1.0, min(1.0, dot / (norm_a * norm_b)))


def prepare_article_embedding_text(
    title: str,
    content: str,
    max_chars: int = 1200,
) -> str:
    """Build concise Title + Lead text optimized for semantic event matching."""
    clean_title = re.sub(r"\s+", " ", title).strip()
    clean_body = re.sub(r"\s+", " ", content).strip()
    if clean_body and clean_body != clean_title:
        combined = f"{clean_title}\n{clean_body}"
    else:
        combined = clean_title
    return combined[:max_chars]


class LocalHashEmbeddingProvider:
    """Zero-cost deterministic Turkish char n-gram + token feature-hashing embedder.

    Uses 3/4-character n-grams so Turkish agglutinative suffixes ('Karataş'ta' vs
    'Karataş Mahallesi'nde') still share strong cosine overlap in local tests/offline dev.
    """

    def __init__(self, dimension: int = 1536) -> None:
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        return self._dimension

    def _hash_feature(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        raw_int = int.from_bytes(digest, "big")
        bucket = raw_int % self._dimension
        sign = 1.0 if ((raw_int >> 63) & 1) == 0 else -1.0
        return bucket, sign

    def _embed_sync(self, text: str) -> list[float]:
        vec = [0.0] * self._dimension
        normalized = tr_lower(text)
        tokens = TOKEN_RE.findall(normalized)
        for token in tokens:
            if len(token) < 2:
                continue
            # Whole word stem feature (higher weight)
            idx, sign = self._hash_feature(f"w:{token}")
            vec[idx] += 2.0 * sign
            # Character 3-grams and 4-grams capture Turkish inflections
            padded = f"<{token}>"
            for n in (3, 4):
                if len(padded) >= n:
                    for pos in range(len(padded) - n + 1):
                        gram = padded[pos : pos + n]
                        g_idx, g_sign = self._hash_feature(f"g{n}:{gram}")
                        vec[g_idx] += 1.0 * g_sign
        return l2_normalize(vec)

    async def embed_text(self, text: str) -> list[float]:
        return self._embed_sync(text)

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_sync(t) for t in texts]


class OpenAIEmbeddingProvider:
    """Async OpenAI `text-embedding-3-small` HTTP adapter."""

    ENDPOINT = "https://api.openai.com/v1/embeddings"

    def __init__(
        self,
        api_key: str,
        model: str = "text-embedding-3-small",
        dimension: int = 1536,
        timeout_seconds: float = 15.0,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self._dimension = dimension
        self.timeout_seconds = timeout_seconds

    @property
    def dimension(self) -> int:
        return self._dimension

    async def embed_text(self, text: str) -> list[float]:
        vectors = await self.embed_batch([text])
        return vectors[0]

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": self.model,
            "input": texts,
            "dimensions": self._dimension,
        }
        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            resp = await client.post(self.ENDPOINT, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
        items = sorted(data["data"], key=lambda row: int(row["index"]))
        return [l2_normalize([float(x) for x in item["embedding"]]) for item in items]


class GeminiEmbeddingProvider:
    """Async Google Gemini `gemini-embedding-001` HTTP adapter with Matryoshka dimension."""

    BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-embedding-001",
        dimension: int = 1536,
        timeout_seconds: float = 15.0,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self._dimension = dimension
        self.timeout_seconds = timeout_seconds

    @property
    def dimension(self) -> int:
        return self._dimension

    async def embed_text(self, text: str) -> list[float]:
        url = f"{self.BASE_URL}/{self.model}:embedContent"
        payload: dict[str, Any] = {
            "model": f"models/{self.model}",
            "content": {"parts": [{"text": text}]},
            "outputDimensionality": self._dimension,
        }
        headers = {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
        }
        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            resp = await client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
        values = [float(x) for x in data["embedding"]["values"]]
        return l2_normalize(values)

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [await self.embed_text(t) for t in texts]


def _is_configured_secret(value: str) -> bool:
    cleaned = value.strip()
    return bool(cleaned) and not cleaned.startswith("your_")


def create_embedding_provider(settings: Settings) -> EmbeddingProviderPort:
    """Select the active embedding provider based on configured environment keys."""
    if _is_configured_secret(settings.gemini_api_key):
        return GeminiEmbeddingProvider(
            api_key=settings.gemini_api_key,
            dimension=settings.embedding_dimension,
        )
    if _is_configured_secret(settings.openai_api_key):
        return OpenAIEmbeddingProvider(
            api_key=settings.openai_api_key,
            dimension=settings.embedding_dimension,
        )
    return LocalHashEmbeddingProvider(dimension=settings.embedding_dimension)
