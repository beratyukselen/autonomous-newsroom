"""Gaziantep Chamber of Pharmacists (gaziantepeo.org.tr) on-duty pharmacy scraper."""

import re
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from bs4 import BeautifulSoup, Tag

from newsroom.application.dto.visual_cards import PharmacyDutyPayload, PharmacyItem
from newsroom.infrastructure.scrapers.http_client import (
    ResilientHttpClient,
    normalize_gaziantep_phone,
    tr_upper,
)

ISTANBUL_TZ = ZoneInfo("Europe/Istanbul")

TR_MONTHS: dict[int, str] = {
    1: "OCAK",
    2: "ŞUBAT",
    3: "MART",
    4: "NİSAN",
    5: "MAYIS",
    6: "HAZİRAN",
    7: "TEMMUZ",
    8: "AĞUSTOS",
    9: "EYLÜL",
    10: "EKİM",
    11: "KASIM",
    12: "ARALIK",
}

TR_WEEKDAYS: dict[int, str] = {
    0: "PAZARTESİ",
    1: "SALI",
    2: "ÇARŞAMBA",
    3: "PERŞEMBE",
    4: "CUMA",
    5: "CUMARTESİ",
    6: "PAZAR",
}

DATE_QUERY_RE = re.compile(r"tarih=(\d{2})\.(\d{2})\.(\d{4})")
PHONE_SPLIT_RE = re.compile(r"Telefon\s*:\s*(.+)$", re.IGNORECASE)
TRAILING_DISTRICT_RE = re.compile(r"\s*/\s*[A-ZÇĞİÖŞÜa-zçğıöşü]+\s*$")


def format_turkish_date(d: date) -> str:
    """Format a date as e.g. '18 KASIM 2026 ÇARŞAMBA'."""
    return f"{d.day} {TR_MONTHS[d.month]} {d.year} {TR_WEEKDAYS[d.weekday()]}"


def clean_pharmacy_address(raw_address: str) -> str:
    """Clean spacing, parentheses, and trailing '/ ŞAHİNBEY' from raw address text."""
    cleaned = TRAILING_DISTRICT_RE.sub("", raw_address)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    cleaned = re.sub(r"\(\s+", "(", cleaned)
    cleaned = re.sub(r"\s+\)", ")", cleaned)
    cleaned = re.sub(r"(?<!\s)\(", " (", cleaned)
    return cleaned.strip()


class GaziantepPharmacyScraper:
    """Scrapes daily on-duty pharmacies from Gaziantep Eczacı Odası official page."""

    DEFAULT_URL = "https://www.gaziantepeo.org.tr/nobetci-eczaneler"

    def __init__(
        self,
        url: str = DEFAULT_URL,
        http_client: ResilientHttpClient | None = None,
    ) -> None:
        self.url = url
        self.http_client = http_client or ResilientHttpClient()

    async def fetch_duty_card(self, district: str = "ŞAHİNBEY") -> PharmacyDutyPayload:
        """Fetch live HTML from gaziantepeo.org.tr and parse target district pharmacies."""
        html = await self.http_client.get_text(self.url)
        return self.parse_html(html, district=district)

    def parse_html(
        self,
        html: str,
        district: str = "ŞAHİNBEY",
        fallback_date: date | None = None,
    ) -> PharmacyDutyPayload:
        """Parse `table.customTable` rows belonging exclusively to `district`."""
        soup = BeautifulSoup(html, "html.parser")
        target_district = tr_upper(district.strip())

        duty_date = fallback_date or datetime.now(ISTANBUL_TZ).date()
        pharmacies: list[PharmacyItem] = []
        in_target_section = False

        for row in soup.select("table.customTable tr"):
            header_cell = row.select_one("td.ilce-baslik")
            if header_cell is not None:
                header_text = tr_upper(header_cell.get_text(" ", strip=True))
                if target_district in header_text:
                    in_target_section = True
                    extracted = self._extract_date_from_header(header_cell)
                    if extracted is not None:
                        duty_date = extracted
                elif in_target_section:
                    # Reached the next district header (e.g. ŞEHİTKAMİL)
                    break
                continue

            if not in_target_section:
                continue

            cells = row.find_all("td", recursive=False)
            if len(cells) < 2:
                continue

            raw_name = re.sub(r"\s+", " ", cells[0].get_text(" ", strip=True))
            if not raw_name:
                continue

            info_lines = [
                line.strip()
                for line in cells[1].get_text("\n", strip=True).splitlines()
                if line.strip()
            ]
            raw_phone = ""
            address_parts: list[str] = []
            for line in info_lines:
                phone_match = PHONE_SPLIT_RE.search(line)
                if phone_match:
                    raw_phone = phone_match.group(1).strip()
                    prefix = line[: phone_match.start()].strip()
                    if prefix:
                        address_parts.append(prefix)
                else:
                    address_parts.append(line)

            pharmacies.append(
                PharmacyItem(
                    name=tr_upper(raw_name),
                    address=clean_pharmacy_address(" ".join(address_parts)),
                    phone=normalize_gaziantep_phone(raw_phone),
                )
            )

        if not pharmacies:
            msg = f"No on-duty pharmacies found for district '{district}'"
            raise ValueError(msg)

        next_morning = duty_date + timedelta(days=1)
        return PharmacyDutyPayload(
            city_badge="GAZİANTEP",
            district_title=target_district,
            duty_start_label=f"{format_turkish_date(duty_date)} AKŞAMINDAN",
            duty_end_label=f"{format_turkish_date(next_morning)} SABAHINA KADAR",
            pharmacies=pharmacies,
        )

    @staticmethod
    def _extract_date_from_header(header_cell: Tag) -> date | None:
        link = header_cell.select_one("a[href]")
        if link is None:
            return None
        href = str(link.get("href", ""))
        match = DATE_QUERY_RE.search(href)
        if not match:
            return None
        day, month, year = int(match.group(1)), int(match.group(2)), int(match.group(3))
        return date(year, month, day)
