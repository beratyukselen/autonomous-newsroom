"""Playwright + Jinja2 + CSS 1080x1350 visual card renderer."""

from newsroom.infrastructure.renderer.jinja_compiler import JinjaSlideCompiler
from newsroom.infrastructure.renderer.playwright_renderer import (
    CANVAS_HEIGHT,
    CANVAS_WIDTH,
    PlaywrightCardRenderer,
)

__all__ = [
    "CANVAS_HEIGHT",
    "CANVAS_WIDTH",
    "JinjaSlideCompiler",
    "PlaywrightCardRenderer",
]
