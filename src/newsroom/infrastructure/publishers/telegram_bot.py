"""Telegram Human-in-the-Loop (HITL) Editor Bot built with aiogram 3.x."""

import asyncio
import contextlib
import html
import re
from collections.abc import Awaitable, Callable
from typing import Literal, Protocol
from uuid import UUID

import structlog
from aiogram import Bot, F, Router
from aiogram.enums import ParseMode
from aiogram.exceptions import (
    RestartingTelegram,
    TelegramBadRequest,
    TelegramNetworkError,
    TelegramRetryAfter,
    TelegramServerError,
)
from aiogram.filters import Command
from aiogram.filters.callback_data import CallbackData
from aiogram.types import (
    CallbackQuery,
    ForceReply,
    FSInputFile,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    InputMediaAudio,
    InputMediaDocument,
    InputMediaPhoto,
    InputMediaVideo,
    Message,
)

from newsroom.core.config import Settings
from newsroom.domain.interfaces.publishers import (
    EditorialReviewPort,
    EditorialReviewRequest,
)
from newsroom.infrastructure.publishers.instagram import _is_configured_secret

logger = structlog.get_logger(__name__)

EditorActionName = Literal["publish", "publish_story", "queue", "regen", "edit", "reject"]


class EditorActionCallback(CallbackData, prefix="ed"):
    """Compact callback payload staying safely within Telegram's 64-byte limit."""

    action: EditorActionName
    post_id: str  # 32-char UUID hex


class EditorActionHandlerProtocol(Protocol):
    """Application workflow port consumed by the Telegram editor router."""

    async def handle_editor_action(
        self,
        post_id: UUID,
        action: EditorActionName,
        *,
        new_caption: str | None = None,
    ) -> str:
        """Execute an editor decision and return a Turkish status confirmation message."""
        ...

    async def format_daily_status_summary(self) -> str:
        """Return a human-readable snapshot of today's daily quota and scheduled queue."""
        ...


def build_editor_keyboard(post_id: UUID) -> InlineKeyboardMarkup:
    """Build the 6-button HITL Telegram inline keyboard for an editorial draft."""
    pid = post_id.hex
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="✅ Hemen Paylaş",
                    callback_data=EditorActionCallback(action="publish", post_id=pid).pack(),
                ),
                InlineKeyboardButton(
                    text="📲 Paylaş + Hikaye",
                    callback_data=EditorActionCallback(action="publish_story", post_id=pid).pack(),
                ),
            ],
            [
                InlineKeyboardButton(
                    text="⏰ Sıraya Ekle",
                    callback_data=EditorActionCallback(action="queue", post_id=pid).pack(),
                ),
                InlineKeyboardButton(
                    text="🎨 Görseli Yenile",
                    callback_data=EditorActionCallback(action="regen", post_id=pid).pack(),
                ),
            ],
            [
                InlineKeyboardButton(
                    text="✏️ Açıklamayı Düzenle",
                    callback_data=EditorActionCallback(action="edit", post_id=pid).pack(),
                ),
                InlineKeyboardButton(
                    text="❌ Reddet",
                    callback_data=EditorActionCallback(action="reject", post_id=pid).pack(),
                ),
            ],
        ]
    )


TELEGRAM_PHOTO_CAPTION_LIMIT = 1024
TELEGRAM_MESSAGE_TEXT_LIMIT = 4096
_HTML_TAG_RE = re.compile(r"<[^>]+>")


def _visible_text_len(html_text: str) -> int:
    """Estimate Telegram's visible character count after HTML entity & tag parsing."""
    return len(html.unescape(_HTML_TAG_RE.sub("", html_text)))


def format_review_message(
    request: EditorialReviewRequest,
    *,
    max_caption_chars: int | None = None,
) -> str:
    """Render an HTML-safe Telegram preview card showing the full Instagram caption by default.

    Instagram captions are at most 2,200 chars while Telegram text messages support 4,096 chars,
    so no caption or hashtag truncation occurs unless `max_caption_chars` is explicitly requested
    or the overall Telegram message would exceed 4,096 visible characters.
    """
    if request.is_breaking_override:
        header = "🚨 <b>ACİL DURUM OVERRIDE — ONAY BEKLİYOR</b>"
    elif request.video_path is not None:
        header = "🎬 <b>YENİ REELS VİDEOSU — EDİTÖR ONAYI</b>"
    else:
        header = "📰 <b>YENİ HABER TASLAĞI — EDİTÖR ONAYI</b>"
    location = (
        f"{request.district} / {request.neighborhood}" if request.neighborhood else request.district
    )
    slot_info = (
        f" | ⏰ Slot: <b>{html.escape(request.next_slot_label)}</b>"
        if request.next_slot_label
        else ""
    )
    if request.video_path is not None:
        slide_label = "9:16 Reels Video"
    elif len(request.image_paths) > 1:
        slide_label = f"{len(request.image_paths)} slayt"
    else:
        slide_label = "Tek görsel"

    caption_preview = request.caption.strip()
    if max_caption_chars is not None and len(caption_preview) > max_caption_chars:
        caption_preview = f"{caption_preview[:max_caption_chars].rstrip()}..."

    def _build_message(cap_text: str) -> str:
        lines = [
            header,
            "",
            f"📌 <b>{html.escape(request.title)}</b>",
            f"📍 {html.escape(location)} | 🏷️ <code>{html.escape(request.category.value)}</code>",
            (
                f"🔥 Keşfet Skoru: <b>{request.explore_score:.1f}/100</b> | "
                f"⚡ Aciliyet: <b>{request.urgency_score}/10</b>{slot_info}"
            ),
            f"🎨 Şablon: <code>{html.escape(request.template_type.value)}</code> ({slide_label})",
            "",
            "<b>📝 Instagram Açıklaması (Tam Metin):</b>",
            f"<i>{html.escape(cap_text)}</i>",
        ]

        if request.review_notes and request.review_notes.strip():
            lines.append("")
            lines.append("<b>📋 Editör Kontrol Listesi (Instagram'a Gitmez):</b>")
            lines.append(html.escape(request.review_notes.strip()))

        if request.source_urls:
            lines.append("")
            lines.append("<b>🔗 Kaynaklar:</b>")
            for idx, url in enumerate(request.source_urls[:3], start=1):
                safe_url = html.escape(url, quote=True)
                lines.append(f'{idx}. <a href="{safe_url}">Kaynağı Aç</a>')

        return "\n".join(lines)

    rendered = _build_message(caption_preview)
    overflow = _visible_text_len(rendered) - (TELEGRAM_MESSAGE_TEXT_LIMIT - 20)
    if overflow > 0 and len(caption_preview) > overflow + 3:
        trimmed = f"{caption_preview[: len(caption_preview) - overflow - 3].rstrip()}..."
        rendered = _build_message(trimmed)
    return rendered


def is_authorized_editor_chat(chat_id: int | str | None, authorized_chat_id: str) -> bool:
    """Verify incoming Telegram interactions originate solely from the configured editor chat."""
    expected = authorized_chat_id.strip()
    if not expected or chat_id is None:
        return False
    return str(chat_id).strip() == expected


class TelegramEditorNotifier:
    """Sends 1080x1350 visual previews and inline controls to the editor via aiogram Bot."""

    def __init__(
        self,
        bot_token: str,
        editor_chat_id: str,
        *,
        max_retries: int = 3,
        retry_base_seconds: float = 1.0,
        bot_factory: Callable[[str], Bot] | None = None,
    ) -> None:
        self.bot_token = bot_token
        self.editor_chat_id = editor_chat_id
        self.max_retries = max(1, max_retries)
        self.retry_base_seconds = max(0.0, retry_base_seconds)
        self._bot_factory = bot_factory or (lambda token: Bot(token=token))

    async def _execute_with_retry[T](
        self,
        operation_name: str,
        action: Callable[[Bot], Awaitable[T]],
    ) -> T:
        """Run a single Telegram Bot API call with fresh-session retries on transient errors."""
        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            retry_delay: float | None = None
            bot = self._bot_factory(self.bot_token)
            try:
                return await action(bot)
            except TelegramRetryAfter as exc:
                last_exc = exc
                if attempt >= self.max_retries:
                    raise
                retry_delay = (
                    min(float(exc.retry_after), 10.0) if self.retry_base_seconds > 0 else 0.0
                )
                logger.warning(
                    "telegram.retry_after",
                    operation=operation_name,
                    attempt=attempt,
                    max_retries=self.max_retries,
                    delay_seconds=retry_delay,
                    error=str(exc),
                )
            except (
                TelegramNetworkError,
                TelegramServerError,
                RestartingTelegram,
                TimeoutError,
                OSError,
            ) as exc:
                last_exc = exc
                if attempt >= self.max_retries:
                    raise
                retry_delay = self.retry_base_seconds * (2 ** (attempt - 1))
                logger.warning(
                    "telegram.transient_error_retry",
                    operation=operation_name,
                    attempt=attempt,
                    max_retries=self.max_retries,
                    delay_seconds=retry_delay,
                    error=str(exc),
                )
            finally:
                with contextlib.suppress(Exception):
                    await bot.session.close()

            if retry_delay is not None and retry_delay > 0:
                await asyncio.sleep(retry_delay)

        assert last_exc is not None  # pragma: no cover
        raise last_exc

    async def send_for_approval(self, request: EditorialReviewRequest) -> str:
        """Deliver single photo or multi-slide album with inline approval buttons."""
        text = format_review_message(request)
        keyboard = build_editor_keyboard(request.post_id)

        existing_paths = [path for path in request.image_paths if path.exists()]
        has_video = request.video_path is not None and request.video_path.exists()
        if has_video:
            video_file = request.video_path
            assert video_file is not None
            await self._execute_with_retry(
                "send_video",
                lambda bot: bot.send_video(
                    chat_id=self.editor_chat_id,
                    video=FSInputFile(video_file),
                    width=1080,
                    height=1920,
                    supports_streaming=True,
                ),
            )
            control_msg = await self._execute_with_retry(
                "send_review_controls",
                lambda bot: bot.send_message(
                    chat_id=self.editor_chat_id,
                    text=text,
                    parse_mode=ParseMode.HTML,
                    reply_markup=keyboard,
                    disable_web_page_preview=True,
                ),
            )
            return str(control_msg.message_id)

        fits_in_photo_caption = (
            _visible_text_len(text) <= TELEGRAM_PHOTO_CAPTION_LIMIT - 24
            and len(text) <= TELEGRAM_PHOTO_CAPTION_LIMIT
        )
        if len(existing_paths) == 1 and fits_in_photo_caption:
            sent = await self._execute_with_retry(
                "send_photo_with_controls",
                lambda bot: bot.send_photo(
                    chat_id=self.editor_chat_id,
                    photo=FSInputFile(existing_paths[0]),
                    caption=text,
                    parse_mode=ParseMode.HTML,
                    reply_markup=keyboard,
                ),
            )
            return str(sent.message_id)

        if len(existing_paths) >= 2:

            async def _send_album(bot: Bot) -> list[Message]:
                album: list[
                    InputMediaAudio | InputMediaDocument | InputMediaPhoto | InputMediaVideo
                ] = [InputMediaPhoto(media=FSInputFile(path)) for path in existing_paths[:10]]
                return await bot.send_media_group(chat_id=self.editor_chat_id, media=album)

            await self._execute_with_retry("send_media_group", _send_album)
        elif len(existing_paths) == 1:
            await self._execute_with_retry(
                "send_photo",
                lambda bot: bot.send_photo(
                    chat_id=self.editor_chat_id,
                    photo=FSInputFile(existing_paths[0]),
                ),
            )

        control_msg = await self._execute_with_retry(
            "send_review_controls",
            lambda bot: bot.send_message(
                chat_id=self.editor_chat_id,
                text=text,
                parse_mode=ParseMode.HTML,
                reply_markup=keyboard,
                disable_web_page_preview=True,
            ),
        )
        return str(control_msg.message_id)

    async def notify_status(
        self,
        message: str,
        *,
        reply_markup: InlineKeyboardMarkup | ForceReply | None = None,
    ) -> None:
        """Send a plain/HTML status update (optionally with inline controls or ForceReply)."""
        await self._execute_with_retry(
            "notify_status",
            lambda bot: bot.send_message(
                chat_id=self.editor_chat_id,
                text=message,
                parse_mode=ParseMode.HTML,
                reply_markup=reply_markup,
                disable_web_page_preview=True,
            ),
        )


class DryRunTelegramNotifier:
    """Offline/test `EditorialReviewPort` recording outgoing review requests in memory."""

    def __init__(self) -> None:
        self.sent_requests: list[EditorialReviewRequest] = []
        self.status_messages: list[str] = []

    async def send_for_approval(self, request: EditorialReviewRequest) -> str:
        """Record an outgoing editorial review card without calling Telegram API."""
        self.sent_requests.append(request)
        msg_id = f"dryrun_tg_{len(self.sent_requests)}"
        logger.info(
            "telegram.dry_run_review_sent",
            message_id=msg_id,
            post_id=str(request.post_id),
            explore_score=request.explore_score,
            slides=len(request.image_paths),
            has_video=request.video_path is not None,
        )
        return msg_id

    async def notify_status(self, message: str) -> None:
        """Record a status notification in memory."""
        self.status_messages.append(message)
        logger.info("telegram.dry_run_status", message=message)


def build_editor_router(
    handler: EditorActionHandlerProtocol,
    authorized_chat_id: str,
) -> Router:
    """Create an aiogram 3.x Router handling commands, inline buttons, and caption edits."""
    router = Router(name="newsroom_editor")
    pending_caption_edits: dict[str, UUID] = {}

    @router.message(Command("start", "status"))
    async def handle_status_command(message: Message) -> None:
        chat_id = message.chat.id if message.chat else None
        if not is_authorized_editor_chat(chat_id, authorized_chat_id):
            logger.warning("telegram.unauthorized_command", chat_id=chat_id)
            return
        summary = await handler.format_daily_status_summary()
        await message.answer(summary, parse_mode=ParseMode.HTML)

    @router.message(Command("cancel"))
    async def handle_cancel_command(message: Message) -> None:
        chat_id = message.chat.id if message.chat else None
        if not is_authorized_editor_chat(chat_id, authorized_chat_id):
            return
        key = str(chat_id)
        if key in pending_caption_edits:
            pending_caption_edits.pop(key, None)
            await message.answer("❎ Başlık/açıklama düzenleme iptal edildi.")
        else:
            await message.answer("Aktif bir düzenleme işlemi bulunmuyor.")

    @router.callback_query(EditorActionCallback.filter())
    async def handle_inline_action(
        query: CallbackQuery,
        callback_data: EditorActionCallback,
    ) -> None:
        chat_id = query.message.chat.id if query.message else None
        if not is_authorized_editor_chat(chat_id, authorized_chat_id):
            logger.warning("telegram.unauthorized_callback", chat_id=chat_id)
            await query.answer("Yetkisiz erişim.", show_alert=True)
            return

        post_id = UUID(callback_data.post_id)
        if callback_data.action == "edit":
            pending_caption_edits[str(chat_id)] = post_id
            await query.answer("Yeni açıklamayı metin olarak gönderin.")
            if isinstance(query.message, Message):
                await query.message.answer(
                    "✏️ Lütfen bu gönderi için yeni Instagram açıklamasını (veya başlığını) "
                    "yazıp gönderin.\n<i>İptal etmek için /cancel yazabilirsiniz.</i>",
                    parse_mode=ParseMode.HTML,
                )
            return

        # Acknowledge callback immediately so slow Meta Graph API calls (>10s)
        # never trigger TelegramBadRequest ("query is too old") before replying.
        ack_labels: dict[EditorActionName, str] = {
            "publish": "🚀 Instagram'da yayınlanıyor...",
            "publish_story": "📲 Gönderi + Hikaye yayınlanıyor...",
            "regen": "🎨 Yeni görsel varyasyonu hazırlanıyor...",
            "queue": "⏰ Sıraya ekleniyor...",
            "reject": "❌ Reddediliyor...",
            "edit": "✏️ Düzenleniyor...",
        }
        with contextlib.suppress(TelegramBadRequest):
            await query.answer(ack_labels.get(callback_data.action, "⏳ İşleniyor..."))

        try:
            result_text = await handler.handle_editor_action(post_id, callback_data.action)
        except Exception as exc:
            logger.exception(
                "telegram.editor_action_failed", post_id=str(post_id), action=callback_data.action
            )
            result_text = (
                f"⚠️ İşlem sırasında hata oluştu: <code>{html.escape(str(exc)[:300])}</code>"
            )

        if isinstance(query.message, Message):
            await query.message.answer(result_text, parse_mode=ParseMode.HTML)

    @router.message(F.text)
    async def handle_caption_edit_reply(message: Message) -> None:
        chat_id = message.chat.id if message.chat else None
        if not is_authorized_editor_chat(chat_id, authorized_chat_id):
            return
        key = str(chat_id)
        post_id = pending_caption_edits.pop(key, None)
        if post_id is None or not message.text:
            return
        result_text = await handler.handle_editor_action(
            post_id,
            "edit",
            new_caption=message.text,
        )
        await message.answer(
            result_text,
            parse_mode=ParseMode.HTML,
            reply_markup=build_editor_keyboard(post_id),
        )

    return router


def create_telegram_notifier(settings: Settings) -> EditorialReviewPort:
    """Factory selecting live TelegramEditorNotifier or offline DryRunTelegramNotifier."""
    if _is_configured_secret(settings.telegram_bot_token) and _is_configured_secret(
        settings.telegram_editor_chat_id
    ):
        return TelegramEditorNotifier(
            bot_token=settings.telegram_bot_token,
            editor_chat_id=settings.telegram_editor_chat_id,
        )
    return DryRunTelegramNotifier()
