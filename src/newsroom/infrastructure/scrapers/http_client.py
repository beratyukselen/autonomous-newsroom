"""Resilient async HTTP client and Turkish text/phone normalization helpers."""

import asyncio
import re
from typing import ClassVar

import httpx

TR_UPPER_MAP = str.maketrans(
    {
        "i": "İ",
        "ı": "I",
        "ğ": "Ğ",
        "ü": "Ü",
        "ş": "Ş",
        "ö": "Ö",
        "ç": "Ç",
    }
)

META_CHARSET_RE = re.compile(rb"<meta[^>]+charset=[\"']?([a-zA-Z0-9_-]+)", re.IGNORECASE)


def tr_upper(text: str) -> str:
    """Convert Turkish text to uppercase preserving dotted 'İ' and dotless 'I'."""
    return text.translate(TR_UPPER_MAP).upper()


def normalize_gaziantep_phone(raw_phone: str, default_area_code: str = "342") -> str:
    """Normalize messy local/mobile Turkish phone numbers to '0 (XXX) XXX-XX-XX'."""
    digits = re.sub(r"\D", "", raw_phone)
    if len(digits) == 7:
        digits = f"0{default_area_code}{digits}"
    elif len(digits) == 10 and not digits.startswith("0"):
        digits = f"0{digits}"
    elif len(digits) == 12 and digits.startswith("90"):
        digits = f"0{digits[2:]}"

    if len(digits) == 11 and digits.startswith("0"):
        area = digits[1:4]
        p1 = digits[4:7]
        p2 = digits[7:9]
        p3 = digits[9:11]
        return f"0 ({area}) {p1}-{p2}-{p3}"

    return raw_phone.strip()


def decode_turkish_html(raw_bytes: bytes, content_type_header: str = "") -> str:
    """Decode HTML/XML bytes handling Turkish legacy iso-8859-9 / windows-1254 pages."""
    header_lower = content_type_header.lower()
    if "iso-8859-9" in header_lower or "windows-1254" in header_lower:
        return raw_bytes.decode("windows-1254", errors="replace")

    head_sample = raw_bytes[:2048]
    meta_match = META_CHARSET_RE.search(head_sample)
    if meta_match:
        declared = meta_match.group(1).decode("ascii", errors="ignore").lower()
        if declared in {"iso-8859-9", "windows-1254", "latin5"}:
            return raw_bytes.decode("windows-1254", errors="replace")

    try:
        return raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return raw_bytes.decode("windows-1254", errors="replace")


class ResilientHttpClient:
    """Async HTTP fetcher with exponential backoff and Turkish charset awareness."""

    DEFAULT_HEADERS: ClassVar[dict[str, str]] = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/131.0.0.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "tr-TR,tr;q=0.9,en-US;q=0.7",
    }

    def __init__(self, timeout_seconds: float = 8.0, max_retries: int = 2) -> None:
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries

    async def get_text(self, url: str, force_encoding: str | None = None) -> str:
        """Fetch URL with retries and decode text cleanly for Turkish portals."""
        last_exc: Exception | None = None
        async with httpx.AsyncClient(
            timeout=self.timeout_seconds,
            follow_redirects=True,
            headers=self.DEFAULT_HEADERS,
        ) as client:
            for attempt in range(1, self.max_retries + 1):
                try:
                    response = await client.get(url)
                    response.raise_for_status()
                    if force_encoding:
                        encoding = (
                            "windows-1254"
                            if force_encoding.lower() in {"iso-8859-9", "latin5"}
                            else force_encoding
                        )
                        return response.content.decode(encoding, errors="replace")
                    content_type = response.headers.get("content-type", "")
                    return decode_turkish_html(response.content, content_type)
                except httpx.HTTPStatusError as exc:
                    last_exc = exc
                    # Never waste time retrying permanent 4xx errors (e.g. 403/404)
                    if 400 <= exc.response.status_code < 500 and exc.response.status_code != 429:
                        break
                    if attempt < self.max_retries:
                        await asyncio.sleep(0.5 * (2 ** (attempt - 1)))
                except httpx.HTTPError as exc:
                    last_exc = exc
                    if attempt < self.max_retries:
                        await asyncio.sleep(0.5 * (2 ** (attempt - 1)))

        msg = f"Failed to fetch {url} after {self.max_retries} attempts: {last_exc}"
        raise RuntimeError(msg) from last_exc
