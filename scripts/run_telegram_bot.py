"""Standalone runner for the Autonomous Newsroom Telegram HITL Editor Bot (aiogram 3.x)."""

import asyncio
import sys
from uuid import UUID

import structlog
from aiogram import Bot, Dispatcher

from newsroom.application.use_cases import EditorialPublishingUseCase
from newsroom.core.config import Settings, TenantProfile, get_settings
from newsroom.core.logging import configure_logging
from newsroom.infrastructure.ai import create_llm_client
from newsroom.infrastructure.db import AsyncSessionLocal, SqlAlchemyPostRepository
from newsroom.infrastructure.publishers import (
    EditorActionName,
    build_editor_router,
    create_instagram_publisher,
    create_telegram_notifier,
)
from newsroom.infrastructure.publishers.instagram import _is_configured_secret
from newsroom.infrastructure.renderer import PlaywrightCardRenderer
from newsroom.infrastructure.vision import create_image_generator

logger = structlog.get_logger(__name__)


class SessionScopedEditorHandler:
    """Opens a fresh async SQLAlchemy session per Telegram command or button callback."""

    def __init__(self, settings: Settings, profile: TenantProfile) -> None:
        self.settings = settings
        self.profile = profile

    async def handle_editor_action(
        self,
        post_id: UUID,
        action: EditorActionName,
        *,
        new_caption: str | None = None,
    ) -> str:
        async with AsyncSessionLocal() as session:
            use_case = EditorialPublishingUseCase(
                profile=self.profile,
                repository=SqlAlchemyPostRepository(session),
                reviewer=create_telegram_notifier(self.settings),
                publisher=create_instagram_publisher(self.settings),
                public_media_base_url=self.settings.public_media_base_url,
                renderer=PlaywrightCardRenderer(),
                llm_client=create_llm_client(self.settings),
                image_generator=create_image_generator(self.settings),
            )
            return await use_case.handle_editor_action(
                post_id,
                action,
                new_caption=new_caption,
            )

    async def format_daily_status_summary(self) -> str:
        async with AsyncSessionLocal() as session:
            use_case = EditorialPublishingUseCase(
                profile=self.profile,
                repository=SqlAlchemyPostRepository(session),
                reviewer=create_telegram_notifier(self.settings),
                publisher=create_instagram_publisher(self.settings),
                public_media_base_url=self.settings.public_media_base_url,
                renderer=PlaywrightCardRenderer(),
                llm_client=create_llm_client(self.settings),
                image_generator=create_image_generator(self.settings),
            )
            return await use_case.format_daily_status_summary()


async def main() -> None:
    """Start the Telegram long-polling editor bot."""
    settings = get_settings()
    configure_logging(log_level=settings.log_level, json_logs=False)

    if not _is_configured_secret(settings.telegram_bot_token) or not _is_configured_secret(
        settings.telegram_editor_chat_id
    ):
        print(
            "⚠️  TELEGRAM_BOT_TOKEN ve TELEGRAM_EDITOR_CHAT_ID .env dosyasında tanımlı değil.\n"
            "Kurulum için:\n"
            "  1) Telegram'da @BotFather ile /newbot diyerek bot token'ı al.\n"
            "  2) @userinfobot'tan kendi sayısal chat ID'ni öğren.\n"
            "  3) .env dosyasına TELEGRAM_BOT_TOKEN=... ve TELEGRAM_EDITOR_CHAT_ID=... ekle.\n"
            "  4) Ardından `make bot` komutunu tekrar çalıştır."
        )
        sys.exit(1)

    profile = settings.load_tenant_profile()
    handler = SessionScopedEditorHandler(settings=settings, profile=profile)
    router = build_editor_router(
        handler=handler,
        authorized_chat_id=settings.telegram_editor_chat_id,
    )

    bot = Bot(token=settings.telegram_bot_token)
    dp = Dispatcher()
    dp.include_router(router)

    publisher = create_instagram_publisher(settings)
    logger.info(
        "telegram.bot_starting",
        profile=profile.profile_id,
        handle=profile.instagram_handle,
        publisher=type(publisher).__name__,
    )
    print(
        f"🤖 Telegram Editör Botu başlatıldı ({profile.instagram_handle}) | "
        f"Instagram Adapter={type(publisher).__name__}"
    )
    try:
        await dp.start_polling(bot)
    finally:
        await bot.session.close()


if __name__ == "__main__":
    asyncio.run(main())
