"""Fault-tolerant live scraper for Gaziantep/Şahinbey Daily Morning Brief Story."""

import asyncio
import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import structlog
from bs4 import BeautifulSoup

from newsroom.application.dto.visual_cards import (
    FuelPriceItem,
    MarketMetricItem,
    MorningBriefPayload,
    WeatherDaySummary,
)
from newsroom.infrastructure.scrapers.http_client import ResilientHttpClient, tr_upper
from newsroom.infrastructure.scrapers.pharmacy_scraper import format_turkish_date

logger = structlog.get_logger(__name__)

ISTANBUL_TZ = ZoneInfo("Europe/Istanbul")

_SHORT_WEEKDAYS_TR: dict[int, str] = {
    0: "Pazartesi",
    1: "Salı",
    2: "Çarşamba",
    3: "Perşembe",
    4: "Cuma",
    5: "Cumartesi",
    6: "Pazar",
}

_FLOAT_RE = re.compile(r"\d+(?:[.,]\d+)?")


def decode_wmo_weather(code: int) -> tuple[str, str]:
    """Map WMO weather interpretation code to `(turkish_condition, icon_key)`."""
    if code == 0:
        return ("Açık ve Güneşli", "sun")
    if code in {1, 2}:
        return ("Parçalı Bulutlu", "partly_cloudy")
    if code == 3:
        return ("Çok Bulutlu", "cloud")
    if code in {45, 48}:
        return ("Sisli ve Puslu", "fog")
    if code in {51, 53, 55, 56, 57}:
        return ("Çiseleyen Yağmur", "rain")
    if code in {61, 63, 65, 66, 67}:
        return ("Yağmurlu", "rain")
    if code in {71, 73, 75, 77, 85, 86}:
        return ("Kar Yağışlı", "snow")
    if code in {80, 81, 82}:
        return ("Sağanak Yağışlı", "rain")
    if code in {95, 96, 99}:
        return ("Gök Gürültülü Fırtına", "storm")
    return ("Parçalı Bulutlu", "partly_cloudy")


def format_try_price(value: float, *, decimals: int = 2) -> str:
    """Format a TRY numeric value with Turkish thousands/decimal separators."""
    if decimals == 0 or value >= 1000.0:
        rounded = round(value)
        return f"{rounded:,}".replace(",", ".") + " ₺"
    formatted = f"{value:,.{decimals}f}"
    # Swap US `,` / `.` to Turkish `.` / `,`
    tr_num = formatted.replace(",", "_").replace(".", ",").replace("_", ".")
    return f"{tr_num} ₺"


def _parse_float(raw: Any) -> float | None:
    if isinstance(raw, (int, float)):
        val = float(raw)
        return val if val > 0 else None
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip().replace("%", "")
    # Handle Turkish thousands dot + decimal comma like "6.035,74"
    if "," in cleaned and "." in cleaned:
        cleaned = cleaned.replace(".", "").replace(",", ".")
    elif "," in cleaned:
        cleaned = cleaned.replace(",", ".")
    match = _FLOAT_RE.search(cleaned)
    if not match:
        return None
    try:
        val = float(match.group(0))
        return val if val > 0 else None
    except ValueError:
        return None


def _parse_change_pct(raw: Any) -> float | None:
    if isinstance(raw, (int, float)):
        return round(float(raw), 2)
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip().replace("%", "").replace(",", ".")
    try:
        return round(float(cleaned), 2)
    except ValueError:
        return None


@dataclass(frozen=True, slots=True)
class WeatherSnapshot:
    """Normalized weather snapshot for the target city/district."""

    current_temp: int
    feels_like: int
    humidity: int
    wind_kmh: int
    current_condition: str
    current_icon: str
    today_min: int
    today_max: int
    today_rain_prob: int
    forecast_days: list[WeatherDaySummary]


def parse_open_meteo_json(
    data: dict[str, Any],
    *,
    today_local: date | None = None,
) -> WeatherSnapshot:
    """Parse Open-Meteo `/v1/forecast` JSON response into a Turkish `WeatherSnapshot`."""
    current = data.get("current") or {}
    daily = data.get("daily") or {}

    cur_code = int(current.get("weather_code", 1))
    cur_label, cur_icon = decode_wmo_weather(cur_code)
    cur_temp = round(float(current.get("temperature_2m", 0.0)))
    feels_like = round(float(current.get("apparent_temperature", cur_temp)))
    humidity = round(float(current.get("relative_humidity_2m", 0.0)))
    wind_kmh = round(float(current.get("wind_speed_10m", 0.0)))

    times = daily.get("time") or []
    codes = daily.get("weather_code") or []
    maxes = daily.get("temperature_2m_max") or []
    mins = daily.get("temperature_2m_min") or []
    rains = daily.get("precipitation_probability_max") or []

    ref_today = today_local or datetime.now(ISTANBUL_TZ).date()
    forecast: list[WeatherDaySummary] = []
    for idx in range(min(3, len(times), len(codes), len(maxes), len(mins))):
        try:
            d_obj = date.fromisoformat(str(times[idx]))
        except ValueError:
            d_obj = ref_today
        if idx == 0 or d_obj == ref_today:
            day_label = "Bugün"
        elif idx == 1:
            day_label = "Yarın"
        else:
            day_label = _SHORT_WEEKDAYS_TR[d_obj.weekday()]

        d_label, d_icon = decode_wmo_weather(int(codes[idx]))
        rain_val = round(float(rains[idx])) if idx < len(rains) and rains[idx] is not None else 0
        forecast.append(
            WeatherDaySummary(
                day_label=day_label,
                icon_key=d_icon,
                condition_label=d_label,
                temp_min=round(float(mins[idx])),
                temp_max=round(float(maxes[idx])),
                rain_prob=rain_val,
            )
        )

    today_min = forecast[0].temp_min if forecast else cur_temp
    today_max = forecast[0].temp_max if forecast else cur_temp
    today_rain = forecast[0].rain_prob if forecast else 0

    return WeatherSnapshot(
        current_temp=cur_temp,
        feels_like=feels_like,
        humidity=humidity,
        wind_kmh=wind_kmh,
        current_condition=cur_label,
        current_icon=cur_icon,
        today_min=today_min,
        today_max=today_max,
        today_rain_prob=today_rain,
        forecast_days=forecast,
    )


def parse_truncgil_v4_json(data: dict[str, Any]) -> list[MarketMetricItem]:
    """Parse Truncgil v4 finance JSON into USD, EUR, Gram Altın, and Çeyrek Altın cards."""
    specs: tuple[tuple[str, str, str, int], ...] = (
        ("USD", "USD", "DOLAR", 2),
        ("EUR", "EUR", "EURO", 2),
        ("GRA", "GA", "GRAM ALTIN", 0),
        ("CEYREKALTIN", "ÇA", "ÇEYREK ALTIN", 0),
    )
    items: list[MarketMetricItem] = []
    for key, code, label, decimals in specs:
        entry = data.get(key)
        if not isinstance(entry, dict):
            continue
        price = _parse_float(entry.get("Selling") or entry.get("Buying"))
        if price is None:
            continue
        items.append(
            MarketMetricItem(
                code=code,
                label=label,
                value_formatted=format_try_price(price, decimals=decimals),
                change_pct=_parse_change_pct(entry.get("Change")),
            )
        )
    return items


def parse_truncgil_v3_json(data: dict[str, Any]) -> list[MarketMetricItem]:
    """Parse Truncgil v3 (`today.json`) Turkish-key finance payload as a second Gold+FX source."""
    specs: tuple[tuple[str, str, str, int], ...] = (
        ("USD", "USD", "DOLAR", 2),
        ("EUR", "EUR", "EURO", 2),
        ("gram-altin", "GA", "GRAM ALTIN", 0),
        ("ceyrek-altin", "ÇA", "ÇEYREK ALTIN", 0),
    )
    items: list[MarketMetricItem] = []
    for key, code, label, decimals in specs:
        entry = data.get(key)
        if not isinstance(entry, dict):
            continue
        price = _parse_float(entry.get("Satış") or entry.get("Alış"))
        if price is None:
            continue
        items.append(
            MarketMetricItem(
                code=code,
                label=label,
                value_formatted=format_try_price(price, decimals=decimals),
                change_pct=_parse_change_pct(entry.get("Değişim")),
            )
        )
    return items


def parse_tcmb_xml(xml_text: str) -> list[MarketMetricItem]:
    """Fallback parser extracting official TCMB USD & EUR selling rates from `today.xml`."""
    root = ET.fromstring(xml_text.lstrip("\ufeff \t\r\n"))
    wanted = {"USD": ("USD", "DOLAR"), "EUR": ("EUR", "EURO")}
    items: list[MarketMetricItem] = []
    for currency in root.findall(".//Currency"):
        code = (currency.attrib.get("CurrencyCode") or "").upper()
        if code not in wanted:
            continue
        raw_sell = currency.findtext("ForexSelling") or currency.findtext("BanknoteSelling")
        price = _parse_float(raw_sell)
        if price is None:
            continue
        short_code, label = wanted[code]
        items.append(
            MarketMetricItem(
                code=short_code,
                label=label,
                value_formatted=format_try_price(price, decimals=2),
                change_pct=None,
            )
        )
    return items


def parse_petrol_ofisi_html(
    html: str,
    *,
    district: str = "ŞAHİNBEY",
) -> list[FuelPriceItem]:
    """Parse Petrol Ofisi Gaziantep district fuel table (Benzin, Motorin, LPG)."""
    soup = BeautifulSoup(html, "html.parser")
    table = soup.select_one("table")
    if table is None:
        return []

    headers = [
        re.sub(r"\s+", " ", th.get_text(" ", strip=True)).lower() for th in table.select("thead th")
    ]
    benzin_idx = next((i for i, h in enumerate(headers) if "kurşunsuz" in h or "benzin" in h), 1)
    motorin_idx = next((i for i, h in enumerate(headers) if "diesel" in h or "motorin" in h), 2)
    lpg_idx = next((i for i, h in enumerate(headers) if "otogaz" in h or "lpg" in h), -1)

    target_ascii = (
        district.upper()
        .replace("Ş", "S")
        .replace("İ", "I")
        .replace("Ğ", "G")
        .replace("Ü", "U")
        .replace("Ö", "O")
        .replace("Ç", "C")
    )

    chosen_cells: list[str] = []
    first_cells: list[str] = []
    for tr in table.select("tbody tr"):
        cells = [re.sub(r"\s+", " ", td.get_text(" ", strip=True)) for td in tr.select("td")]
        if len(cells) < 3:
            continue
        if not first_cells:
            first_cells = cells
        row_key = (
            cells[0]
            .upper()
            .replace("Ş", "S")
            .replace("İ", "I")
            .replace("Ğ", "G")
            .replace("Ü", "U")
            .replace("Ö", "O")
            .replace("Ç", "C")
        )
        if target_ascii in row_key:
            chosen_cells = cells
            break

    row = chosen_cells or first_cells
    if not row:
        return []

    fuels: list[FuelPriceItem] = []
    for label, col_idx in (("BENZİN", benzin_idx), ("MOTORİN", motorin_idx), ("LPG", lpg_idx)):
        if col_idx < 0 or col_idx >= len(row):
            continue
        val = _parse_float(row[col_idx])
        if val is not None:
            fuels.append(
                FuelPriceItem(
                    label=label,
                    price_formatted=format_try_price(val, decimals=2),
                )
            )
    return fuels


def parse_opet_fuel_json(
    records: list[dict[str, Any]],
    *,
    district: str = "ŞAHİNBEY",
) -> list[FuelPriceItem]:
    """Fallback parser for Opet official province fuel JSON API."""
    if not records:
        return []
    target_norm = tr_upper(district.strip())
    selected = next(
        (r for r in records if target_norm in tr_upper(str(r.get("districtName", "")))),
        records[0],
    )
    prices = selected.get("prices") or []
    benzin: float | None = None
    motorin: float | None = None
    lpg: float | None = None
    for item in prices:
        name = str(item.get("productName", "")).lower()
        amt = _parse_float(item.get("amount"))
        if amt is None:
            continue
        if "benzin" in name and benzin is None:
            benzin = amt
        elif "motorin" in name and motorin is None:
            motorin = amt
        elif ("lpg" in name or "otogaz" in name) and lpg is None:
            lpg = amt

    fuels: list[FuelPriceItem] = []
    if benzin is not None:
        fuels.append(FuelPriceItem(label="BENZİN", price_formatted=format_try_price(benzin)))
    if motorin is not None:
        fuels.append(FuelPriceItem(label="MOTORİN", price_formatted=format_try_price(motorin)))
    if lpg is not None:
        fuels.append(FuelPriceItem(label="LPG", price_formatted=format_try_price(lpg)))
    return fuels


def _select_morning_backdrop(icon_key: str) -> str | None:
    """Select a weather-matched curated Gaziantep studio backdrop if available."""
    backdrops_dir = Path("assets/backdrops")
    if not backdrops_dir.is_dir():
        backdrops_dir = Path(__file__).resolve().parents[4] / "assets" / "backdrops"
    if not backdrops_dir.is_dir():
        return None

    preferred = {
        "snow": ("kar_1.jpg", "hava_1.jpg", "belediye_1.jpg"),
        "rain": ("hava_1.jpg", "belediye_1.jpg"),
        "storm": ("hava_1.jpg", "belediye_1.jpg"),
    }.get(icon_key, ("belediye_1.jpg", "hava_1.jpg"))

    for filename in preferred:
        candidate = backdrops_dir / filename
        if candidate.is_file():
            return str(candidate.resolve())
    return None


class GaziantepMorningBriefScraper:
    """Collects live Gaziantep/Şahinbey weather, gold/FX, and pump fuel prices concurrently."""

    OPEN_METEO_URL = (
        "https://api.open-meteo.com/v1/forecast"
        "?latitude={lat}&longitude={lon}"
        "&current=temperature_2m,apparent_temperature,weather_code,"
        "relative_humidity_2m,wind_speed_10m"
        "&daily=weather_code,temperature_2m_max,temperature_2m_min,"
        "precipitation_probability_max"
        "&timezone=Europe/Istanbul&forecast_days=3"
    )
    TRUNCGIL_URL = "https://finans.truncgil.com/v4/today.json"
    TRUNCGIL_V3_URL = "https://finans.truncgil.com/today.json"
    TCMB_URL = "https://www.tcmb.gov.tr/kurlar/today.xml"
    PETROL_OFISI_URL = (
        "https://www.petrolofisi.com.tr/akaryakit-fiyatlari/gaziantep-akaryakit-fiyatlari"
    )
    OPET_API_URL = "https://api.opet.com.tr/api/fuelprices/prices?ProvinceCode=27"

    def __init__(self, http_client: ResilientHttpClient | None = None) -> None:
        self.http_client = http_client or ResilientHttpClient(timeout_seconds=10.0, max_retries=2)

    async def _fetch_weather(self, lat: float, lon: float) -> WeatherSnapshot | None:
        try:
            url = self.OPEN_METEO_URL.format(lat=lat, lon=lon)
            raw = await self.http_client.get_text(url)
            return parse_open_meteo_json(json.loads(raw))
        except Exception as exc:
            logger.warning("morning_brief.weather_failed", error=str(exc)[:180])
            return None

    async def _fetch_markets(self) -> list[MarketMetricItem]:
        try:
            raw = await self.http_client.get_text(self.TRUNCGIL_URL)
            items = parse_truncgil_v4_json(json.loads(raw))
            if items:
                return items
        except Exception as exc:
            logger.warning("morning_brief.truncgil_v4_failed", error=str(exc)[:180])

        try:
            raw_v3 = await self.http_client.get_text(self.TRUNCGIL_V3_URL)
            items_v3 = parse_truncgil_v3_json(json.loads(raw_v3))
            if items_v3:
                return items_v3
        except Exception as exc:
            logger.warning("morning_brief.truncgil_v3_failed", error=str(exc)[:180])

        try:
            xml_text = await self.http_client.get_text(self.TCMB_URL)
            return parse_tcmb_xml(xml_text)
        except Exception as exc:
            logger.warning("morning_brief.tcmb_failed", error=str(exc)[:180])
            return []

    async def _fetch_fuels(self, district: str) -> list[FuelPriceItem]:
        try:
            html = await self.http_client.get_text(self.PETROL_OFISI_URL)
            items = parse_petrol_ofisi_html(html, district=district)
            if items:
                return items
        except Exception as exc:
            logger.warning("morning_brief.petrol_ofisi_failed", error=str(exc)[:180])

        try:
            raw = await self.http_client.get_text(self.OPET_API_URL)
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return parse_opet_fuel_json(parsed, district=district)
        except Exception as exc:
            logger.warning("morning_brief.opet_failed", error=str(exc)[:180])
        return []

    async def fetch_morning_brief(
        self,
        *,
        city: str = "Gaziantep",
        district: str = "Şahinbey",
        latitude: float = 37.0469,
        longitude: float = 37.3685,
        brand_name: str = "ŞAHİNBEY SON DAKİKA",
        instagram_handle: str = "@sahinbeysondakika",
    ) -> MorningBriefPayload:
        """Fetch weather, markets, and fuel prices in parallel and assemble Story DTO."""
        weather, markets, fuels = await asyncio.gather(
            self._fetch_weather(latitude, longitude),
            self._fetch_markets(),
            self._fetch_fuels(district),
        )
        if weather is None and not markets and not fuels:
            msg = "Failed to fetch any morning brief data (weather, markets, and fuel all failed)."
            raise RuntimeError(msg)

        now_local = datetime.now(ISTANBUL_TZ).date()
        icon_key = weather.current_icon if weather is not None else "partly_cloudy"
        return MorningBriefPayload(
            brand_name=tr_upper(brand_name),
            instagram_handle=instagram_handle,
            city=tr_upper(city),
            district=tr_upper(district),
            greeting=f"GÜNAYDIN {tr_upper(district)}",
            date_label=format_turkish_date(now_local),
            current_temp=weather.current_temp if weather else None,
            feels_like=weather.feels_like if weather else None,
            humidity=weather.humidity if weather else None,
            wind_kmh=weather.wind_kmh if weather else None,
            current_condition=weather.current_condition if weather else "",
            current_icon=icon_key,
            today_min=weather.today_min if weather else None,
            today_max=weather.today_max if weather else None,
            today_rain_prob=weather.today_rain_prob if weather else None,
            forecast_days=weather.forecast_days if weather else [],
            markets=markets,
            fuels=fuels,
            background_image=_select_morning_backdrop(icon_key),
        )
