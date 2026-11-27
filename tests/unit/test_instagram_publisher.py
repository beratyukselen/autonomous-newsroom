"""Unit tests for Meta Instagram Graph API v21 publisher and safe DryRun adapter."""

import json
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np
import pytest

from newsroom.core.config import Settings
from newsroom.infrastructure.publishers.instagram import (
    DryRunInstagramPublisher,
    MetaInstagramGraphPublisher,
    create_instagram_publisher,
    ensure_jpeg_asset,
    resolve_public_media_urls,
)


def test_resolve_public_media_urls_maps_local_and_remote_paths() -> None:
    urls = resolve_public_media_urls(
        ["output/live_ai/card_01.png", "https://cdn.example.com/photo.jpg"],
        public_media_base_url="https://news.sahinbey.dev/media/",
    )
    assert urls == [
        "https://news.sahinbey.dev/media/live_ai/card_01.png",
        "https://cdn.example.com/photo.jpg",
    ]

    with pytest.raises(ValueError, match="PUBLIC_MEDIA_BASE_URL"):
        resolve_public_media_urls(["output/live_ai/card_01.png"], public_media_base_url="")

    fallback = resolve_public_media_urls(
        ["output/live_ai/card_01.png"],
        public_media_base_url="",
        allow_local_fallback=True,
    )
    assert fallback == ["https://dryrun.local/media/live_ai/card_01.png"]


async def test_dry_run_instagram_publisher_single_and_carousel() -> None:
    pub = DryRunInstagramPublisher()
    single = await pub.publish_post(["https://example.com/1.png"], "Şahinbey son dakika")
    assert single.dry_run is True
    assert single.is_carousel is False
    assert single.slide_count == 1
    assert single.media_id.startswith("dryrun_ig_")

    carousel = await pub.publish_post(
        ["https://example.com/1.png", "https://example.com/2.png"],
        "2 slaytlı viral karusel",
    )
    assert carousel.dry_run is True
    assert carousel.is_carousel is True
    assert carousel.slide_count == 2
    assert len(pub.published_history) == 2

    with pytest.raises(ValueError, match="between 2 and 10"):
        await pub.publish_carousel(["https://example.com/only_one.png"], "Invalid")


async def test_meta_graph_publisher_single_image_uses_bearer_auth_and_polls() -> None:
    calls: list[tuple[str, str, dict[str, Any] | None]] = []
    poll_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal poll_count
        # Security invariant: token MUST be in Authorization header, NEVER in URL query string
        assert request.headers.get("authorization") == "Bearer secret-ig-token"
        assert "secret-ig-token" not in str(request.url)

        body = json.loads(request.content.decode("utf-8")) if request.content else None
        calls.append((request.method, request.url.path, body))

        if request.method == "POST" and request.url.path.endswith("/17841400001/media"):
            return httpx.Response(200, json={"id": "container_100"})
        if request.method == "GET" and request.url.path.endswith("/container_100"):
            poll_count += 1
            status = "IN_PROGRESS" if poll_count == 1 else "FINISHED"
            return httpx.Response(200, json={"status_code": status})
        if request.method == "POST" and request.url.path.endswith("/17841400001/media_publish"):
            assert body == {"creation_id": "container_100"}
            return httpx.Response(200, json={"id": "ig_media_999"})
        if request.method == "GET" and request.url.path.endswith("/ig_media_999"):
            return httpx.Response(200, json={"permalink": "https://www.instagram.com/p/ABC123/"})
        return httpx.Response(404, json={"error": "unexpected"})

    publisher = MetaInstagramGraphPublisher(
        access_token="secret-ig-token",
        business_account_id="17841400001",
        poll_interval_seconds=0.0,
        transport=httpx.MockTransport(handler),
    )
    res = await publisher.publish_post(["https://media.site/card.png"], "Test başlık #şahinbey")

    assert res.dry_run is False
    assert res.is_carousel is False
    assert res.media_id == "ig_media_999"
    assert res.permalink == "https://www.instagram.com/p/ABC123/"
    assert poll_count == 2
    assert calls[0][2] == {
        "image_url": "https://media.site/card.png",
        "caption": "Test başlık #şahinbey",
    }


async def test_meta_graph_publisher_carousel_three_step_flow() -> None:
    child_counter = 0
    parent_payload: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal child_counter, parent_payload
        body = json.loads(request.content.decode("utf-8")) if request.content else {}

        if request.method == "POST" and request.url.path.endswith("/media"):
            if body.get("is_carousel_item") is True:
                child_counter += 1
                return httpx.Response(200, json={"id": f"child_{child_counter}"})
            if body.get("media_type") == "CAROUSEL":
                parent_payload = body
                return httpx.Response(200, json={"id": "carousel_parent_1"})
        if request.method == "GET" and "fields=status_code" in str(request.url):
            return httpx.Response(200, json={"status_code": "FINISHED"})
        if request.method == "POST" and request.url.path.endswith("/media_publish"):
            assert body == {"creation_id": "carousel_parent_1"}
            return httpx.Response(200, json={"id": "ig_carousel_777"})
        if request.method == "GET" and request.url.path.endswith("/ig_carousel_777"):
            return httpx.Response(200, json={"permalink": "https://www.instagram.com/p/CAR777/"})
        return httpx.Response(400, json={"error": "bad"})

    publisher = MetaInstagramGraphPublisher(
        access_token="secret-ig-token",
        business_account_id="17841400001",
        poll_interval_seconds=0.0,
        transport=httpx.MockTransport(handler),
    )
    res = await publisher.publish_post(
        ["https://media.site/slide_1.png", "https://media.site/slide_2.png"],
        "Karusel açıklaması",
    )

    assert res.is_carousel is True
    assert res.slide_count == 2
    assert res.media_id == "ig_carousel_777"
    assert parent_payload == {
        "media_type": "CAROUSEL",
        "children": "child_1,child_2",
        "caption": "Karusel açıklaması",
    }


async def test_meta_graph_publisher_raises_on_container_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(200, json={"id": "bad_container"})
        return httpx.Response(200, json={"status_code": "ERROR", "status": "Unsupported aspect"})

    publisher = MetaInstagramGraphPublisher(
        access_token="secret-ig-token",
        business_account_id="17841400001",
        poll_interval_seconds=0.0,
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(RuntimeError, match="status_code=ERROR"):
        await publisher.publish_single("https://media.site/bad.png", "Caption")


def test_create_instagram_publisher_factory() -> None:
    offline = create_instagram_publisher(
        Settings(instagram_access_token="your_instagram_graph_api_token_here")
    )
    assert isinstance(offline, DryRunInstagramPublisher)

    live = create_instagram_publisher(
        Settings(
            instagram_access_token="EAAGrealToken123",
            instagram_business_account_id="17841400001",
        )
    )
    assert isinstance(live, MetaInstagramGraphPublisher)


def test_ensure_jpeg_asset_converts_png_for_meta_graph_api(tmp_path: Path) -> None:
    png_path = tmp_path / "card.png"
    sample = np.full((135, 108, 3), 42, dtype=np.uint8)
    ok, buf = cv2.imencode(".png", sample)
    assert ok
    png_path.write_bytes(buf.tobytes())

    jpg_path = ensure_jpeg_asset(png_path)
    assert jpg_path.suffix == ".jpg"
    assert jpg_path.exists()
    assert jpg_path.read_bytes()[:2] == b"\xff\xd8"  # Valid JPEG SOI header

    urls = resolve_public_media_urls(
        [png_path],
        public_media_base_url="https://media.sahinbey.dev/media",
        convert_local_png_to_jpeg=True,
    )
    assert urls[0].endswith("/card.jpg")
