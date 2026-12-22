"""Meta Instagram Graph API v21.0 publisher (Single Feed + Carousel) and safe DryRun adapter."""

import asyncio
import hashlib
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np
import structlog

from newsroom.core.config import Settings
from newsroom.domain.interfaces.publishers import (
    InstagramPublisherPort,
    PublishedMediaResult,
)

logger = structlog.get_logger(__name__)

_PLACEHOLDER_PREFIXES = ("your_", "changeme", "sk-placeholder")


def _is_configured_secret(value: str) -> bool:
    cleaned = value.strip()
    if not cleaned:
        return False
    lowered = cleaned.lower()
    return not any(lowered.startswith(prefix) for prefix in _PLACEHOLDER_PREFIXES)


def ensure_jpeg_asset(image_path: Path, *, quality: int = 95) -> Path:
    """Convert a local PNG/WebP card to a high-quality sRGB JPEG required by Meta Graph API.

    Meta's Instagram Content Publishing endpoint rejects PNG files; this helper creates a
    sibling `.jpg` using UTF-8-safe OpenCV buffers and leaves existing `.jpg`/`.jpeg` untouched.
    """
    if image_path.suffix.lower() in {".jpg", ".jpeg"} or not image_path.exists():
        return image_path

    raw_bytes = np.frombuffer(image_path.read_bytes(), dtype=np.uint8)
    decoded = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
    if decoded is None:
        msg = f"Unable to decode image for JPEG conversion: {image_path}"
        raise ValueError(msg)

    ok, encoded = cv2.imencode(".jpg", decoded, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        msg = f"Failed to encode JPEG image: {image_path}"
        raise RuntimeError(msg)

    jpeg_path = image_path.with_suffix(".jpg")
    jpeg_path.write_bytes(encoded.tobytes())
    return jpeg_path


def resolve_public_media_urls(
    image_paths: Sequence[str | Path],
    public_media_base_url: str,
    *,
    allow_local_fallback: bool = False,
    convert_local_png_to_jpeg: bool = False,
) -> list[str]:
    """Map local rendered paths under `output/` to publicly reachable HTTPS URLs.

    Meta's Instagram Graph API crawlers require public HTTPS JPEG URLs for `image_url`.
    """
    base = public_media_base_url.strip().rstrip("/")
    resolved: list[str] = []

    for raw_item in image_paths:
        text = str(raw_item).strip()
        if text.startswith(("http://", "https://")):
            resolved.append(text)
            continue

        local_path = Path(text)
        if convert_local_png_to_jpeg and local_path.exists():
            local_path = ensure_jpeg_asset(local_path)

        normalized = local_path.as_posix().lstrip("./")
        rel_path = normalized
        for marker in ("/state/media/", "/output/", "/media/"):
            if marker in rel_path:
                rel_path = rel_path.rsplit(marker, maxsplit=1)[1]
                break
        else:
            rel_path = (
                rel_path.removeprefix("output/").removeprefix("state/media/").removeprefix("media/")
            )
            if local_path.is_absolute():
                rel_path = local_path.name

        if base:
            resolved.append(f"{base}/{rel_path}")
        elif allow_local_fallback:
            resolved.append(f"https://dryrun.local/media/{rel_path}")
        else:
            msg = (
                "PUBLIC_MEDIA_BASE_URL must be configured with a public HTTPS base URL "
                f"before publishing local asset '{text}' to Meta Instagram Graph API."
            )
            raise ValueError(msg)

    return resolved


class MetaInstagramGraphPublisher:
    """Async Meta Instagram Graph API publisher supporting Single Feed and Carousels.

    Authenticates via `Authorization: Bearer <token>` HTTP header rather than URL
    query parameters so access tokens never leak into HTTP logs or tracebacks.
    """

    GRAPH_BASE_URL = "https://graph.facebook.com"

    def __init__(
        self,
        access_token: str,
        business_account_id: str,
        *,
        api_version: str = "v21.0",
        timeout_seconds: float = 30.0,
        poll_interval_seconds: float = 2.0,
        max_poll_attempts: int = 15,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.access_token = access_token
        self.business_account_id = business_account_id
        self.api_version = api_version
        self.timeout_seconds = timeout_seconds
        self.poll_interval_seconds = poll_interval_seconds
        self.max_poll_attempts = max_poll_attempts
        self._transport = transport

    @property
    def _base_endpoint(self) -> str:
        return f"{self.GRAPH_BASE_URL}/{self.api_version}"

    @property
    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.access_token}",
            "Content-Type": "application/json",
        }

    def _build_client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            timeout=self.timeout_seconds,
            headers=self._headers,
            transport=self._transport,
        )

    async def _post_json(
        self,
        client: httpx.AsyncClient,
        path: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        url = f"{self._base_endpoint}/{path.lstrip('/')}"
        resp = await client.post(url, json=payload)
        try:
            resp.raise_for_status()
        except httpx.HTTPStatusError as exc:
            detail = resp.text[:400]
            msg = f"Instagram Graph API error ({resp.status_code}) on {path}: {detail}"
            raise RuntimeError(msg) from exc
        data: dict[str, Any] = resp.json()
        return data

    async def _wait_for_container_ready(
        self,
        client: httpx.AsyncClient,
        container_id: str,
        *,
        max_attempts: int | None = None,
        poll_interval_seconds: float | None = None,
    ) -> None:
        """Poll container processing status until Meta marks it FINISHED."""
        url = f"{self._base_endpoint}/{container_id}"
        attempts = max_attempts if max_attempts is not None else self.max_poll_attempts
        interval = (
            poll_interval_seconds
            if poll_interval_seconds is not None
            else self.poll_interval_seconds
        )
        for attempt in range(1, attempts + 1):
            resp = await client.get(url, params={"fields": "status_code,status"})
            resp.raise_for_status()
            payload: dict[str, Any] = resp.json()
            status_code = str(payload.get("status_code", "FINISHED")).upper()

            if status_code in {"FINISHED", "PUBLISHED"}:
                return
            if status_code in {"ERROR", "EXPIRED"}:
                msg = (
                    f"Instagram media container {container_id} failed with "
                    f"status_code={status_code}: {payload.get('status', '')}"
                )
                raise RuntimeError(msg)

            if attempt < attempts and interval > 0:
                await asyncio.sleep(interval)

        msg = f"Timed out waiting for Instagram container {container_id} to become FINISHED."
        raise RuntimeError(msg)

    async def _fetch_permalink(
        self,
        client: httpx.AsyncClient,
        media_id: str,
    ) -> str | None:
        """Best-effort fetch of the published post's public Instagram permalink."""
        url = f"{self._base_endpoint}/{media_id}"
        try:
            resp = await client.get(url, params={"fields": "permalink"})
            if resp.status_code == 200:
                link = resp.json().get("permalink")
                return str(link) if link else None
        except httpx.HTTPError:
            return None
        return None

    async def _publish_container_with_retry(
        self,
        client: httpx.AsyncClient,
        creation_id: str,
        *,
        max_attempts: int = 4,
    ) -> dict[str, Any]:
        """Call `media_publish` with settle wait + backoff retry for Meta 2207006 propagation."""
        if self.poll_interval_seconds > 0:
            await asyncio.sleep(min(1.5, self.poll_interval_seconds))

        retryable_markers = (
            "2207006",
            "2207027",
            "9007",
            "does not exist",
            "not available",
            '"is_transient":true',
            '"is_transient": true',
        )
        last_exc: Exception | None = None
        for attempt in range(1, max(1, max_attempts) + 1):
            try:
                return await self._post_json(
                    client,
                    f"{self.business_account_id}/media_publish",
                    {"creation_id": creation_id},
                )
            except RuntimeError as exc:
                last_exc = exc
                err_text = str(exc)
                is_retryable = any(marker in err_text for marker in retryable_markers)
                if not is_retryable or attempt >= max_attempts:
                    raise
                delay = (2.0 * attempt) if self.poll_interval_seconds > 0 else 0.0
                logger.warning(
                    "instagram.media_publish_retry",
                    creation_id=creation_id,
                    attempt=attempt,
                    max_attempts=max_attempts,
                    delay_seconds=delay,
                    error=err_text[:180],
                )
                if delay > 0:
                    await asyncio.sleep(delay)

        assert last_exc is not None  # pragma: no cover
        raise last_exc

    async def publish_single(self, image_url: str, caption: str) -> PublishedMediaResult:
        """Publish a single-image Instagram feed post via the 2-step container API."""
        async with self._build_client() as client:
            container = await self._post_json(
                client,
                f"{self.business_account_id}/media",
                {"image_url": image_url, "caption": caption},
            )
            creation_id = str(container["id"])
            await self._wait_for_container_ready(client, creation_id)

            published = await self._publish_container_with_retry(client, creation_id)
            media_id = str(published["id"])
            permalink = await self._fetch_permalink(client, media_id)

        logger.info(
            "instagram.published_single",
            media_id=media_id,
            permalink=permalink,
        )
        return PublishedMediaResult(
            media_id=media_id,
            is_carousel=False,
            slide_count=1,
            dry_run=False,
            permalink=permalink,
            published_at=datetime.now(UTC),
        )

    async def publish_carousel(
        self,
        image_urls: Sequence[str],
        caption: str,
    ) -> PublishedMediaResult:
        """Publish a 2-to-10 slide Instagram carousel via child + parent container API."""
        urls = list(image_urls)
        if len(urls) < 2 or len(urls) > 10:
            msg = f"Instagram carousel requires between 2 and 10 slides, got {len(urls)}."
            raise ValueError(msg)

        async with self._build_client() as client:
            child_ids: list[str] = []
            for idx, img_url in enumerate(urls, start=1):
                child = await self._post_json(
                    client,
                    f"{self.business_account_id}/media",
                    {"image_url": img_url, "is_carousel_item": True},
                )
                child_id = str(child["id"])
                await self._wait_for_container_ready(client, child_id)
                child_ids.append(child_id)
                logger.debug(
                    "instagram.carousel_child_ready",
                    slide=idx,
                    total=len(urls),
                    child_id=child_id,
                )

            parent = await self._post_json(
                client,
                f"{self.business_account_id}/media",
                {
                    "media_type": "CAROUSEL",
                    "children": ",".join(child_ids),
                    "caption": caption,
                },
            )
            carousel_id = str(parent["id"])
            await self._wait_for_container_ready(client, carousel_id)

            published = await self._publish_container_with_retry(client, carousel_id)
            media_id = str(published["id"])
            permalink = await self._fetch_permalink(client, media_id)

        logger.info(
            "instagram.published_carousel",
            media_id=media_id,
            slide_count=len(urls),
            permalink=permalink,
        )
        return PublishedMediaResult(
            media_id=media_id,
            is_carousel=True,
            slide_count=len(urls),
            dry_run=False,
            permalink=permalink,
            published_at=datetime.now(UTC),
        )

    async def publish_post(
        self,
        image_urls: Sequence[str],
        caption: str,
    ) -> PublishedMediaResult:
        """Automatically dispatch single-image vs multi-slide carousel publishing."""
        urls = list(image_urls)
        if not urls:
            msg = "At least one image URL is required to publish an Instagram post."
            raise ValueError(msg)
        if len(urls) == 1:
            return await self.publish_single(urls[0], caption)
        return await self.publish_carousel(urls, caption)

    async def publish_story(self, image_url: str) -> PublishedMediaResult:
        """Publish a 9:16 JPEG Instagram Story via `media_type=STORIES` 2-step container API."""
        cleaned_url = image_url.strip()
        if not cleaned_url:
            msg = "A public HTTPS JPEG URL is required to publish an Instagram Story."
            raise ValueError(msg)

        async with self._build_client() as client:
            container = await self._post_json(
                client,
                f"{self.business_account_id}/media",
                {"media_type": "STORIES", "image_url": cleaned_url},
            )
            creation_id = str(container["id"])
            await self._wait_for_container_ready(client, creation_id)

            published = await self._publish_container_with_retry(client, creation_id)
            media_id = str(published["id"])
            permalink = await self._fetch_permalink(client, media_id)

        logger.info(
            "instagram.published_story",
            media_id=media_id,
            permalink=permalink,
        )
        return PublishedMediaResult(
            media_id=media_id,
            is_carousel=False,
            slide_count=1,
            dry_run=False,
            permalink=permalink,
            published_at=datetime.now(UTC),
        )

    async def publish_reel(
        self,
        video_url: str,
        caption: str,
        *,
        share_to_feed: bool = True,
        thumb_offset_ms: int = 1200,
    ) -> PublishedMediaResult:
        """Publish a 9:16 MP4 Instagram Reel via `media_type=REELS` 2-step container API."""
        cleaned_url = video_url.strip()
        if not cleaned_url:
            msg = "A public HTTPS MP4 URL is required to publish an Instagram Reel."
            raise ValueError(msg)

        container_payload: dict[str, Any] = {
            "media_type": "REELS",
            "video_url": cleaned_url,
            "caption": caption,
            "share_to_feed": share_to_feed,
        }
        if thumb_offset_ms >= 0:
            container_payload["thumb_offset"] = thumb_offset_ms

        reel_poll_interval = (
            max(self.poll_interval_seconds, 2.5) if self.poll_interval_seconds > 0 else 0.0
        )

        async with self._build_client() as client:
            container = await self._post_json(
                client,
                f"{self.business_account_id}/media",
                container_payload,
            )
            creation_id = str(container["id"])
            await self._wait_for_container_ready(
                client,
                creation_id,
                max_attempts=max(self.max_poll_attempts, 45),
                poll_interval_seconds=reel_poll_interval,
            )

            published = await self._publish_container_with_retry(client, creation_id)
            media_id = str(published["id"])
            permalink = await self._fetch_permalink(client, media_id)

        logger.info(
            "instagram.published_reel",
            media_id=media_id,
            permalink=permalink,
            share_to_feed=share_to_feed,
        )
        return PublishedMediaResult(
            media_id=media_id,
            is_carousel=False,
            slide_count=1,
            dry_run=False,
            permalink=permalink,
            published_at=datetime.now(UTC),
        )


class DryRunInstagramPublisher:
    """Safe offline/local Instagram publisher used when Meta credentials are not configured."""

    def __init__(self) -> None:
        self.published_history: list[dict[str, Any]] = []

    def _make_dryrun_id(self, image_urls: Sequence[str], caption: str) -> str:
        raw = f"{'|'.join(image_urls)}::{caption}::{len(self.published_history)}"
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
        return f"dryrun_ig_{digest}"

    async def publish_single(self, image_url: str, caption: str) -> PublishedMediaResult:
        """Simulate single-image Instagram publishing safely."""
        return await self.publish_post([image_url], caption)

    async def publish_carousel(
        self,
        image_urls: Sequence[str],
        caption: str,
    ) -> PublishedMediaResult:
        """Simulate carousel Instagram publishing safely."""
        urls = list(image_urls)
        if len(urls) < 2 or len(urls) > 10:
            msg = f"Instagram carousel requires between 2 and 10 slides, got {len(urls)}."
            raise ValueError(msg)
        return await self.publish_post(urls, caption)

    async def publish_post(
        self,
        image_urls: Sequence[str],
        caption: str,
    ) -> PublishedMediaResult:
        """Record a dry-run publication without making external Meta API calls."""
        urls = list(image_urls)
        if not urls:
            msg = "At least one image URL is required to publish an Instagram post."
            raise ValueError(msg)

        media_id = self._make_dryrun_id(urls, caption)
        now = datetime.now(UTC)
        is_carousel = len(urls) > 1
        record = {
            "media_id": media_id,
            "image_urls": urls,
            "caption": caption,
            "is_carousel": is_carousel,
            "published_at": now.isoformat(),
        }
        self.published_history.append(record)
        logger.info(
            "instagram.dry_run_published",
            media_id=media_id,
            is_carousel=is_carousel,
            slide_count=len(urls),
        )
        return PublishedMediaResult(
            media_id=media_id,
            is_carousel=is_carousel,
            slide_count=len(urls),
            dry_run=True,
            permalink=f"https://instagram.com/p/{media_id}",
            published_at=now,
        )

    async def publish_story(self, image_url: str) -> PublishedMediaResult:
        """Simulate Instagram Story publishing safely without external API calls."""
        cleaned_url = image_url.strip()
        if not cleaned_url:
            msg = "A public HTTPS JPEG URL is required to publish an Instagram Story."
            raise ValueError(msg)

        media_id = self._make_dryrun_id([cleaned_url], "STORIES")
        now = datetime.now(UTC)
        record = {
            "media_id": media_id,
            "image_url": cleaned_url,
            "is_story": True,
            "published_at": now.isoformat(),
        }
        self.published_history.append(record)
        logger.info("instagram.dry_run_story_published", media_id=media_id)
        return PublishedMediaResult(
            media_id=media_id,
            is_carousel=False,
            slide_count=1,
            dry_run=True,
            permalink=f"https://instagram.com/stories/sahinbeysondakika/{media_id}/",
            published_at=now,
        )

    async def publish_reel(
        self,
        video_url: str,
        caption: str,
        *,
        share_to_feed: bool = True,
        thumb_offset_ms: int = 1200,
    ) -> PublishedMediaResult:
        """Simulate Instagram Reel publishing safely without external API calls."""
        cleaned_url = video_url.strip()
        if not cleaned_url:
            msg = "A public HTTPS MP4 URL is required to publish an Instagram Reel."
            raise ValueError(msg)

        media_id = self._make_dryrun_id([cleaned_url], f"REELS::{caption}")
        now = datetime.now(UTC)
        record = {
            "media_id": media_id,
            "video_url": cleaned_url,
            "caption": caption,
            "is_reel": True,
            "share_to_feed": share_to_feed,
            "thumb_offset_ms": thumb_offset_ms,
            "published_at": now.isoformat(),
        }
        self.published_history.append(record)
        logger.info(
            "instagram.dry_run_reel_published",
            media_id=media_id,
            share_to_feed=share_to_feed,
        )
        return PublishedMediaResult(
            media_id=media_id,
            is_carousel=False,
            slide_count=1,
            dry_run=True,
            permalink=f"https://instagram.com/reel/{media_id}/",
            published_at=now,
        )


def create_instagram_publisher(settings: Settings) -> InstagramPublisherPort:
    """Factory selecting MetaInstagramGraphPublisher or safe DryRunInstagramPublisher."""
    if _is_configured_secret(settings.instagram_access_token) and _is_configured_secret(
        settings.instagram_business_account_id
    ):
        return MetaInstagramGraphPublisher(
            access_token=settings.instagram_access_token,
            business_account_id=settings.instagram_business_account_id,
            api_version=settings.instagram_graph_api_version,
        )
    return DryRunInstagramPublisher()
