"""Playwright Headless Chromium adapter for rendering 1080x1350 PNG cards."""

from pathlib import Path

import structlog
from playwright.async_api import async_playwright

from newsroom.application.dto.visual_cards import BaseCardPayload, MorningBriefPayload
from newsroom.infrastructure.renderer.jinja_compiler import JinjaSlideCompiler

logger = structlog.get_logger(__name__)

CANVAS_WIDTH = 1080
CANVAS_HEIGHT = 1350
STORY_WIDTH = 1080
STORY_HEIGHT = 1920


class PlaywrightCardRenderer:
    """Renders compiled Jinja2 HTML slides into crisp 1080x1350 PNG images."""

    def __init__(
        self,
        compiler: JinjaSlideCompiler | None = None,
        width: int = CANVAS_WIDTH,
        height: int = CANVAS_HEIGHT,
        device_scale_factor: int = 1,
    ) -> None:
        self.compiler = compiler or JinjaSlideCompiler()
        self.width = width
        self.height = height
        self.device_scale_factor = device_scale_factor

    async def render_card(
        self,
        payload: BaseCardPayload,
        output_dir: Path,
        filename_prefix: str,
    ) -> list[Path]:
        """Compile HTML slides and capture PNG screenshots using headless Chromium."""
        html_slides = self.compiler.compile_slides(payload)
        return await self.render_html_slides(
            html_slides=html_slides,
            output_dir=output_dir,
            filename_prefix=filename_prefix,
        )

    async def render_html_slides(
        self,
        html_slides: list[str],
        output_dir: Path,
        filename_prefix: str,
    ) -> list[Path]:
        """Render raw HTML slide strings into 1080x1350 PNG files."""
        output_dir.mkdir(parents=True, exist_ok=True)
        total = len(html_slides)
        rendered_paths: list[Path] = []

        async with async_playwright() as pw:
            browser = await pw.chromium.launch(headless=True)
            try:
                context = await browser.new_context(
                    viewport={"width": self.width, "height": self.height},
                    device_scale_factor=self.device_scale_factor,
                )
                page = await context.new_page()

                for idx, html in enumerate(html_slides, start=1):
                    filename = (
                        f"{filename_prefix}.png"
                        if total == 1
                        else f"{filename_prefix}_{idx:02d}.png"
                    )
                    target_path = output_dir / filename

                    await page.set_content(html, wait_until="networkidle")
                    await page.evaluate("() => document.fonts.ready")
                    await page.screenshot(
                        path=str(target_path),
                        type="png",
                        clip={
                            "x": 0,
                            "y": 0,
                            "width": self.width,
                            "height": self.height,
                        },
                    )
                    rendered_paths.append(target_path)
                    logger.info(
                        "renderer.slide_rendered",
                        slide=idx,
                        total=total,
                        path=str(target_path),
                    )
            finally:
                await browser.close()

        return rendered_paths

    async def render_story_reshare(
        self,
        *,
        post_image: Path | str,
        output_path: Path,
        instagram_handle: str,
        brand_name: str,
        location_badge: str | None = None,
        slide_count: int = 1,
        logo_path: str = "assets/logo.jpg",
        cta_primary: str | None = None,
        cta_secondary: str | None = None,
        footer_chip: str | None = None,
    ) -> Path:
        """Render a 1080x1920 (9:16) Instagram Story card wrapping a published feed image."""
        story_html = self.compiler.compile_story_reshare(
            post_image=post_image,
            instagram_handle=instagram_handle,
            brand_name=brand_name,
            location_badge=location_badge,
            slide_count=slide_count,
            logo_path=logo_path,
            cta_primary=cta_primary,
            cta_secondary=cta_secondary,
            footer_chip=footer_chip,
        )
        return await self._capture_story_html(story_html, output_path)

    async def render_morning_brief_story(
        self,
        payload: MorningBriefPayload,
        output_path: Path,
    ) -> Path:
        """Render a 1080x1920 (9:16) Gaziantep Morning Brief Story PNG."""
        story_html = self.compiler.compile_morning_brief_story(payload)
        return await self._capture_story_html(story_html, output_path)

    async def _capture_story_html(self, story_html: str, output_path: Path) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)

        async with async_playwright() as pw:
            browser = await pw.chromium.launch(headless=True)
            try:
                context = await browser.new_context(
                    viewport={"width": STORY_WIDTH, "height": STORY_HEIGHT},
                    device_scale_factor=self.device_scale_factor,
                )
                page = await context.new_page()
                await page.set_content(story_html, wait_until="networkidle")
                await page.evaluate("() => document.fonts.ready")
                await page.screenshot(
                    path=str(output_path),
                    type="png",
                    clip={
                        "x": 0,
                        "y": 0,
                        "width": STORY_WIDTH,
                        "height": STORY_HEIGHT,
                    },
                )
                logger.info(
                    "renderer.story_rendered",
                    width=STORY_WIDTH,
                    height=STORY_HEIGHT,
                    path=str(output_path),
                )
            finally:
                await browser.close()

        return output_path
