"""GASKİ official water outage API scraper and Toroslar EDAŞ press bulletin parser."""

import re
from datetime import date, datetime
from zoneinfo import ZoneInfo

from bs4 import BeautifulSoup, Tag

from newsroom.application.dto.visual_cards import OutageBlockItem, UtilityOutagePayload
from newsroom.domain.enums import VisualTheme
from newsroom.infrastructure.scrapers.http_client import ResilientHttpClient, tr_upper
from newsroom.infrastructure.scrapers.pharmacy_scraper import TR_MONTHS, TR_WEEKDAYS

ISTANBUL_TZ = ZoneInfo("Europe/Istanbul")

# Matches e.g. "17.11.2026 günü 23 ile 18.11.2026 günü 07 arasında"
GASKI_HOUR_SPAN_RE = re.compile(
    r"günü\s+(\d{1,2})(?:[:.](\d{2}))?\s+ile\s+.*?günü\s+(\d{1,2})(?:[:.](\d{2}))?\s+arasında",
    re.IGNORECASE,
)
START_TIME_RE = re.compile(r"(\d{2}/\d{2}/\d{4})\s+(\d{2}:\d{2})")
TIME_RANGE_RE = re.compile(r"(\d{1,2}[:.]\d{2})\s*[-–]\s*(\d{1,2}[:.]\d{2})")


def _date_and_day_labels(target_date: date) -> tuple[str, str]:
    date_label = f"{target_date.day} {TR_MONTHS[target_date.month]} {target_date.year}"
    day_label = TR_WEEKDAYS[target_date.weekday()]
    return date_label, day_label


class GaskiWaterOutageScraper:
    """Scrapes water outages from GASKİ's public `/api/kesinti_list.php` endpoint."""

    DEFAULT_API_URL = "https://gaski.gov.tr/api/kesinti_list.php"

    def __init__(
        self,
        api_url: str = DEFAULT_API_URL,
        http_client: ResilientHttpClient | None = None,
    ) -> None:
        self.api_url = api_url
        self.http_client = http_client or ResilientHttpClient()

    async def fetch_outage_card(self, district: str = "ŞAHİNBEY") -> UtilityOutagePayload | None:
        """Fetch live GASKİ HTML fragment and build an outage card if district matches."""
        html = await self.http_client.get_text(self.api_url)
        return self.parse_html(html, district=district)

    def parse_html(
        self,
        html: str,
        district: str = "ŞAHİNBEY",
        reference_date: date | None = None,
    ) -> UtilityOutagePayload | None:
        """Parse `.single-address-booking-wrapper` blocks filtered by target district."""
        soup = BeautifulSoup(html, "html.parser")
        target = tr_upper(district.strip())
        today = reference_date or datetime.now(ISTANBUL_TZ).date()

        blocks: list[OutageBlockItem] = []

        for wrapper in soup.select(".single-address-booking-wrapper"):
            matched_neighborhoods: list[str] = []
            for cat in wrapper.select(".footer .category"):
                raw_cat = tr_upper(re.sub(r"\s+", " ", cat.get_text(" ", strip=True)))
                if f"({target})" in raw_cat or target in raw_cat:
                    clean_nh = re.sub(r"\s*\([^)]*\)\s*", "", raw_cat).strip()
                    if clean_nh:
                        matched_neighborhoods.append(clean_nh)

            if not matched_neighborhoods:
                continue

            header_el = wrapper.select_one(".header-booking .name p")
            raw_title = (
                re.sub(r"\s+", " ", header_el.get_text(" ", strip=True))
                if header_el is not None
                else "SU KESİNTİSİ"
            )

            addr_el = wrapper.select_one(".body .address")
            description = (
                re.sub(r"\s+", " ", addr_el.get_text(" ", strip=True))
                if addr_el is not None
                else ""
            )

            time_range = self._extract_time_range(wrapper, description)
            reason = self._extract_reason(raw_title, description)

            blocks.append(
                OutageBlockItem(
                    time_range=time_range,
                    district=f"{target} İLÇESİ",
                    reason=tr_upper(reason),
                    affected_streets=", ".join(matched_neighborhoods),
                )
            )

        if not blocks:
            return None

        date_label, day_label = _date_and_day_labels(today)
        return UtilityOutagePayload(
            theme=VisualTheme.OCEAN_CIVIC,
            utility_kind="SU",
            district_header=f"{target}'DE",
            date_label=date_label,
            day_label=day_label,
            source_name="GASKİ",
            disclaimer=(
                "Şebeke bakım ve arıza çalışmalarının tamamlanmasının ardından "
                "mahallelere kademeli olarak su verilecektir."
            ),
            outages=blocks,
        )

    @staticmethod
    def _extract_time_range(wrapper: Tag, description: str) -> str:
        span_match = GASKI_HOUR_SPAN_RE.search(description)
        if span_match:
            h1 = int(span_match.group(1))
            m1 = span_match.group(2) or "00"
            h2 = int(span_match.group(3))
            m2 = span_match.group(4) or "00"
            return f"{h1:02d}:{m1} - {h2:02d}:{m2}"

        numbers_text = " ".join(
            el.get_text(" ", strip=True) for el in wrapper.select(".body .number")
        )
        start_match = START_TIME_RE.search(numbers_text)
        if start_match:
            return f"{start_match.group(2)} - GÜN İÇİ"

        return "GÜN BOYU"

    @staticmethod
    def _extract_reason(raw_title: str, description: str) -> str:
        lower_desc = description.lower()
        if "bakım ve onarım" in lower_desc:
            return f"{raw_title} • ŞEBEKE BAKIM VE ONARIM"
        if "arıza" in lower_desc:
            return f"{raw_title} • ANA HAT ARIZA ONARIMI"
        return raw_title


class PowerOutageBulletinParser:
    """Parses Toroslar EDAŞ press bulletin text into multi-slide `UtilityOutagePayload`."""

    BLOCK_SPLIT_RE = re.compile(r"\n\s*\n+")
    REASON_RE = re.compile(r"(?:Kesinti\s*Nedeni|Nedeni)\s*:\s*([^\n]+)", re.IGNORECASE)
    STREETS_RE = re.compile(
        r"(?:Etkilenecek\s*(?:Cadde\s*/?\s*Sokak(?:lar)?|Yerler|Bölgeler)|Mahalle/Sokak)\s*:\s*(.+)",
        re.IGNORECASE | re.DOTALL,
    )

    def parse_bulletin_text(
        self,
        raw_text: str,
        district: str = "ŞAHİNBEY",
        reference_date: date | None = None,
    ) -> UtilityOutagePayload | None:
        """Parse structured press bulletin blocks belonging to `district`."""
        target = tr_upper(district.strip())
        today = reference_date or datetime.now(ISTANBUL_TZ).date()
        blocks: list[OutageBlockItem] = []

        for chunk in self.BLOCK_SPLIT_RE.split(raw_text.strip()):
            chunk_upper = tr_upper(chunk)
            # If another Gaziantep district is explicitly named and target isn't, skip it
            if (
                any(
                    other in chunk_upper
                    for other in ("ŞEHİTKAMİL", "NİZİP", "OĞUZELİ", "İSLAHİYE", "NURDAĞI")
                )
                and target not in chunk_upper
            ):
                continue

            time_match = TIME_RANGE_RE.search(chunk)
            if not time_match:
                continue

            t_start = time_match.group(1).replace(".", ":")
            t_end = time_match.group(2).replace(".", ":")
            if len(t_start.split(":")[0]) == 1:
                t_start = f"0{t_start}"
            if len(t_end.split(":")[0]) == 1:
                t_end = f"0{t_end}"

            reason_match = self.REASON_RE.search(chunk)
            reason = (
                tr_upper(reason_match.group(1).strip())
                if reason_match
                else "ŞEBEKE İYİLEŞTİRME VE BAKIM ÇALIŞMASI"
            )

            streets_match = self.STREETS_RE.search(chunk)
            streets_raw = streets_match.group(1) if streets_match else chunk[time_match.end() :]
            streets = tr_upper(re.sub(r"\s+", " ", streets_raw).strip(" -:;,."))
            if not streets:
                continue

            blocks.append(
                OutageBlockItem(
                    time_range=f"{t_start} - {t_end}",
                    district=f"{target} İLÇESİ",
                    reason=reason,
                    affected_streets=streets,
                )
            )

        if not blocks:
            return None

        date_label, day_label = _date_and_day_labels(today)
        return UtilityOutagePayload(
            theme=VisualTheme.AMBER_UTILITY,
            utility_kind="ELEKTRİK",
            district_header=f"{target}'DE",
            date_label=date_label,
            day_label=day_label,
            source_name="Toroslar EDAŞ",
            outages=blocks,
        )
