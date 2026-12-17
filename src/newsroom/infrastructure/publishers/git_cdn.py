"""Pre-publish GitHub branch CDN sync for $0 serverless auto-published Instagram media."""

import asyncio
import subprocess
from collections.abc import Sequence
from pathlib import Path

import httpx
import structlog

from newsroom.infrastructure.publishers.instagram import resolve_public_media_urls

logger = structlog.get_logger(__name__)


def _run_git(state_dir: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=state_dir,
        check=False,
        capture_output=True,
        text=True,
    )


async def wait_for_cdn_urls(
    urls: Sequence[str],
    *,
    poll_attempts: int = 15,
    poll_interval_seconds: float = 2.0,
    transport: httpx.AsyncBaseTransport | None = None,
) -> None:
    """Poll public HTTPS media URLs until GitHub Edge CDN serves HTTP 200 image/video for all."""
    http_urls = [u for u in urls if u.startswith(("http://", "https://"))]
    if not http_urls:
        return

    async with httpx.AsyncClient(
        timeout=10.0,
        follow_redirects=True,
        transport=transport,
    ) as client:
        last_errors: dict[str, str] = {}
        for attempt in range(1, poll_attempts + 1):
            all_ready = True
            last_errors.clear()
            for url in http_urls:
                try:
                    resp = await client.head(url)
                    content_type = resp.headers.get("content-type", "").lower()
                    if resp.status_code == 200 and (
                        not content_type
                        or content_type.startswith(("image/", "video/", "application/octet-stream"))
                    ):
                        continue
                    all_ready = False
                    last_errors[url] = f"status={resp.status_code} content_type={content_type!r}"
                except httpx.HTTPError as exc:
                    all_ready = False
                    last_errors[url] = str(exc)

            if all_ready:
                logger.info("git_cdn.media_ready", count=len(http_urls), attempt=attempt)
                return

            if attempt < poll_attempts:
                await asyncio.sleep(poll_interval_seconds)

    msg = f"CDN media did not become reachable in time: {last_errors}"
    raise RuntimeError(msg)


async def sync_media_to_git_cdn(
    *,
    state_dir: Path,
    media_paths: Sequence[Path],
    public_media_base_url: str,
    branch: str = "serverless-state",
    poll_attempts: int = 15,
    poll_interval_seconds: float = 2.0,
    transport: httpx.AsyncBaseTransport | None = None,
) -> list[str]:
    """Commit & push newly rendered JPEGs to the git CDN branch and wait for HTTP 200.

    Acts as a no-op when running locally without a git-backed `state_dir` or non-GitHub CDN URL.
    """
    public_urls = resolve_public_media_urls(
        media_paths,
        public_media_base_url,
        allow_local_fallback=True,
        convert_local_png_to_jpeg=False,
    )
    if (
        not (state_dir / ".git").exists()
        or "raw.githubusercontent.com" not in public_media_base_url
    ):
        return public_urls

    resolved_state = state_dir.resolve()
    rel_paths: list[str] = []
    for path in media_paths:
        resolved_file = path.resolve()
        try:
            rel_paths.append(resolved_file.relative_to(resolved_state).as_posix())
        except ValueError:
            rel_paths.append(f"media/{path.name}")

    _run_git(state_dir, "config", "user.name", "newsroom-bot[bot]")
    _run_git(state_dir, "config", "user.email", "newsroom-bot@users.noreply.github.com")

    add_proc = _run_git(state_dir, "add", "--", *rel_paths)
    if add_proc.returncode != 0:
        msg = f"git add failed for CDN media: {add_proc.stderr.strip()}"
        raise RuntimeError(msg)

    diff_proc = _run_git(state_dir, "diff", "--cached", "--quiet")
    if diff_proc.returncode != 0:
        commit_proc = _run_git(
            state_dir,
            "commit",
            "-m",
            "chore(media): upload auto-publish media assets to CDN",
        )
        if commit_proc.returncode != 0:
            msg = f"git commit failed for CDN media: {commit_proc.stderr.strip()}"
            raise RuntimeError(msg)

        push_proc = _run_git(state_dir, "push", "origin", branch)
        if push_proc.returncode != 0:
            msg = f"git push failed for CDN media: {push_proc.stderr.strip()}"
            raise RuntimeError(msg)
        logger.info("git_cdn.pushed_media", branch=branch, files=rel_paths)

    await wait_for_cdn_urls(
        public_urls,
        poll_attempts=poll_attempts,
        poll_interval_seconds=poll_interval_seconds,
        transport=transport,
    )
    return public_urls
