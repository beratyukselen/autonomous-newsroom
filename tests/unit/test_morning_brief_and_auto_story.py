"""Unit tests for Morning Brief Story scraper, template, quota exemption, and Pharmacy Story."""

import json
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

import cv2
import numpy as np
import pytest

from newsroom.application.dto.visual_cards import (
    FuelPriceItem,
    MarketMetricItem,
    MorningBriefPayload,
    WeatherDaySummary,
)
from newsroom.application.use_cases.publishing import EditorialPublishingUseCase
from newsroom.core.config import Settings
from newsroom.domain.entities import GeneratedPostEntity
from newsroom.domain.enums import ApprovalStatus, EventCategory, TemplateType
from newsroom.infrastructure.db.json_state_repository import JsonFilePostRepository
from newsroom.infrastructure.db.post_repository import InMemoryPostRepository
from newsroom.infrastructure.publishers.instagram import DryRunInstagramPublisher
from newsroom.infrastructure.publishers.telegram_bot import DryRunTelegramNotifier
from newsroom.infrastructure.renderer.jinja_compiler import JinjaSlideCompiler
from newsroom.infrastructure.scrapers.morning_brief_scraper import (
    GaziantepMorningBriefScraper,
    decode_wmo_weather,
    format_try_price,
    parse_open_meteo_json,
    parse_opet_fuel_json,
    parse_petrol_ofisi_html,
    parse_tcmb_xml,
    parse_truncgil_v3_json,
    parse_truncgil_v4_json,
)

_SCRIPTS_DIR = str(Path(__file__).resolve().parents[2] / "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import serverless_runner  # noqa: E402


class _FakeHttp:
    def __init__(self, responses: dict[str, str]) -> None:
        self.responses = responses

    async def get_text(self, url: str, force_encoding: str | None = None) -> str:
        del force_encoding
        for prefix, payload in self.responses.items():
            if url.startswith(prefix):
                return payload
        msg = f"Unreachable URL: {url}"
        raise RuntimeError(msg)


def _write_tiny_image(path: Path, *, ext: str = ".jpg") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.zeros((40, 32, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(ext, img)
    assert ok
    path.write_bytes(buf.tobytes())
    return path


def test_turkish_price_formatting_and_wmo_codes() -> None:
    assert format_try_price(51.2606, decimals=2) == "51,26 ₺"
    assert format_try_price(6035.74, decimals=0) == "6.036 ₺"
    assert format_try_price(9982.4, decimals=2) == "9.982 ₺"

    assert decode_wmo_weather(0) == ("Açık ve Güneşli", "sun")
    assert decode_wmo_weather(61) == ("Yağmurlu", "rain")
    assert decode_wmo_weather(73) == ("Kar Yağışlı", "snow")
    assert decode_wmo_weather(95) == ("Gök Gürültülü Fırtına", "storm")


def test_parse_open_meteo_json_builds_three_day_turkish_forecast() -> None:
    payload = {
        "current": {
            "temperature_2m": 4.4,
            "apparent_temperature": 2.1,
            "weather_code": 61,
            "relative_humidity_2m": 91,
            "wind_speed_10m": 5.4,
        },
        "daily": {
            "time": ["2026-12-15", "2026-12-16", "2026-12-17"],
            "weather_code": [61, 80, 0],
            "temperature_2m_max": [6.8, 8.2, 10.1],
            "temperature_2m_min": [3.9, 4.6, 1.2],
            "precipitation_probability_max": [35, 25, 0],
        },
    }
    snap = parse_open_meteo_json(payload, today_local=date(2026, 12, 15))

    assert snap.current_temp == 4
    assert snap.feels_like == 2
    assert snap.current_condition == "Yağmurlu"
    assert snap.current_icon == "rain"
    assert len(snap.forecast_days) == 3
    assert [d.day_label for d in snap.forecast_days] == ["Bugün", "Yarın", "Perşembe"]
    assert snap.forecast_days[2].icon_key == "sun"


def test_market_parsers_truncgil_v4_v3_and_tcmb_fallback() -> None:
    v4 = {
        "USD": {"Buying": 51.17, "Selling": 51.26, "Change": -0.02},
        "EUR": {"Buying": 54.95, "Selling": 55.20, "Change": -0.01},
        "GRA": {"Buying": 6034.0, "Selling": 6035.74, "Change": 0.05},
        "CEYREKALTIN": {"Buying": 9840.0, "Selling": 9990.0, "Change": 0.23},
    }
    items_v4 = parse_truncgil_v4_json(v4)
    assert [i.code for i in items_v4] == ["USD", "EUR", "GA", "ÇA"]
    assert items_v4[0].value_formatted == "51,26 ₺"
    assert items_v4[0].trend == "down"
    assert items_v4[2].value_formatted == "6.036 ₺"
    assert items_v4[2].trend == "up"

    v3 = {
        "USD": {"Satış": "51,27", "Değişim": "%-0,02"},
        "EUR": {"Satış": "55,21", "Değişim": "%0,00"},
        "gram-altin": {"Satış": "6.035,74", "Değişim": "%0,05"},
        "ceyrek-altin": {"Satış": "9.990,00", "Değişim": "%0,23"},
    }
    items_v3 = parse_truncgil_v3_json(v3)
    assert len(items_v3) == 4
    assert items_v3[2].value_formatted == "6.036 ₺"

    tcmb_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <Tarih_Date>
      <Currency CurrencyCode="USD"><ForexSelling>51.2300</ForexSelling></Currency>
      <Currency CurrencyCode="EUR"><ForexSelling>55.1500</ForexSelling></Currency>
    </Tarih_Date>"""
    tcmb_items = parse_tcmb_xml(tcmb_xml)
    assert [i.code for i in tcmb_items] == ["USD", "EUR"]
    assert tcmb_items[0].value_formatted == "51,23 ₺"


def test_fuel_parsers_petrol_ofisi_and_opet_fallback() -> None:
    po_html = """
    <table>
      <thead>
        <tr>
          <th>Şehir</th><th>V/Max Kurşunsuz 95</th><th>V/Max Diesel</th><th>PO/gaz Otogaz</th>
        </tr>
      </thead>
      <tbody>
        <tr><td>ARABAN</td><td>77.00</td><td>88.10</td><td>47.00</td></tr>
        <tr><td>SAHINBEY</td><td>76.80 TL/LT</td><td>87.90 TL/LT</td><td>46.71 TL/LT</td></tr>
      </tbody>
    </table>
    """
    po_fuels = parse_petrol_ofisi_html(po_html, district="Şahinbey")
    assert [(f.label, f.price_formatted) for f in po_fuels] == [
        ("BENZİN", "76,80 ₺"),
        ("MOTORİN", "87,90 ₺"),
        ("LPG", "46,71 ₺"),
    ]

    opet_records = [
        {
            "districtName": "ŞAHİNBEY",
            "prices": [
                {"productName": "Kurşunsuz Benzin 95", "amount": 76.92},
                {"productName": "Motorin UltraForce", "amount": 87.98},
            ],
        }
    ]
    opet_fuels = parse_opet_fuel_json(opet_records, district="Şahinbey")
    assert [(f.label, f.price_formatted) for f in opet_fuels] == [
        ("BENZİN", "76,92 ₺"),
        ("MOTORİN", "87,98 ₺"),
    ]


async def test_morning_brief_scraper_isolates_partial_failures_and_compiles_html() -> None:
    meteo_json = json.dumps(
        {
            "current": {
                "temperature_2m": 8.0,
                "apparent_temperature": 7.0,
                "weather_code": 0,
                "relative_humidity_2m": 55,
                "wind_speed_10m": 4.0,
            },
            "daily": {
                "time": ["2026-12-15"],
                "weather_code": [0],
                "temperature_2m_max": [14.0],
                "temperature_2m_min": [4.0],
                "precipitation_probability_max": [0],
            },
        }
    )
    # Fuel endpoints intentionally missing -> scraper degrades gracefully!
    scraper = GaziantepMorningBriefScraper(
        http_client=_FakeHttp({"https://api.open-meteo.com": meteo_json})  # type: ignore[arg-type]
    )
    brief = await scraper.fetch_morning_brief()
    assert brief.current_temp == 8
    assert brief.fuels == []

    html_doc = JinjaSlideCompiler().compile_morning_brief_story(brief)
    assert "GÜNAYDIN ŞAHİNBEY" in html_doc
    assert "Açık ve Güneşli" in html_doc

    # If ALL 3 providers fail, raise clear RuntimeError
    broken = GaziantepMorningBriefScraper(http_client=_FakeHttp({}))  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="Failed to fetch any morning brief data"):
        await broken.fetch_morning_brief()


async def test_morning_brief_record_is_exempt_from_daily_ai_quota(tmp_path: Path) -> None:
    repo = JsonFilePostRepository(tmp_path / "state.json")
    now = datetime.now(UTC)
    brief_entity = GeneratedPostEntity(
        cluster_id=uuid4(),
        template_type=TemplateType.BREAKING_NEWS,
        template_payload={
            "title": "15 ARALIK 2026 SALI — GÜNAYDIN ŞAHİNBEY",
            "is_story_only": True,
            "utility_kind": "MORNING_BRIEF",
        },
        rendered_image_path="state/media/sahinbey_morning.jpg",
        caption="GÜNAYDIN ŞAHİNBEY",
        approval_status=ApprovalStatus.AUTO_APPROVED,
        instagram_media_id="ig_story_morning_1",
        published_at=now,
    )
    saved = await repo.create_post(brief_entity, category=EventCategory.HAVA)
    repo.set_daily_marker("morning_brief:20261215", str(saved.id))

    assert repo.is_daily_marker_published("morning_brief:20261215") is True
    stats = await repo.get_today_publish_stats(since_utc=now - timedelta(hours=1))
    assert stats.published_ai_today == 0
    assert stats.last_published_at is None
    assert repo.get_recent_post_titles(hours=48) == []
    assert repo.get_recent_post_fingerprints(hours=48) == []


async def test_pharmacy_story_uses_tailored_pharmacy_cta_labels(tmp_path: Path) -> None:
    recorded: list[dict[str, Any]] = []

    class _RecordingStoryRenderer:
        async def render_story_reshare(self, **kwargs: Any) -> Path:
            recorded.append(kwargs)
            return _write_tiny_image(kwargs["output_path"], ext=".png")

    profile = Settings(active_profile="sahinbey").load_tenant_profile()
    repo = InMemoryPostRepository()
    publisher = DryRunInstagramPublisher()
    workflow = EditorialPublishingUseCase(
        profile=profile,
        repository=repo,
        reviewer=DryRunTelegramNotifier(),
        publisher=publisher,
        story_renderer=_RecordingStoryRenderer(),
        regen_output_dir=tmp_path / "media",
    )

    pharm_card = _write_tiny_image(tmp_path / "media" / "sahinbey_pharmacy.jpg", ext=".jpg")
    outcome = await workflow.submit_post(
        cluster_id=uuid4(),
        title="Şahinbey Nöbetçi Eczaneler",
        category=EventCategory.ECZANE,
        template_type=TemplateType.PHARMACY_DUTY,
        rendered_paths=[pharm_card],
        caption="Nöbetçi eczaneler listesi",
        urgency_score=8,
    )
    assert outcome.published_result is not None

    reply = await workflow.handle_editor_action(outcome.post_id, "publish_story")
    assert "Instagram Hikayesi Yayınlandı" in reply
    assert len(recorded) == 1
    assert recorded[0]["cta_primary"] == "NÖBETÇİ ECZANELER"
    assert recorded[0]["cta_secondary"] == "KAYDET & PAYLAŞ"
    assert recorded[0]["footer_chip"] == "NÖBETÇİ ECZANE"


async def test_cmd_morning_brief_publishes_once_and_is_idempotent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sample_brief = MorningBriefPayload(
        date_label="15 ARALIK 2026 SALI",
        current_temp=6,
        feels_like=4,
        humidity=70,
        current_condition="Parçalı Bulutlu",
        current_icon="partly_cloudy",
        today_min=3,
        today_max=11,
        today_rain_prob=10,
        forecast_days=[
            WeatherDaySummary(
                day_label="Bugün",
                icon_key="partly_cloudy",
                condition_label="Parçalı Bulutlu",
                temp_min=3,
                temp_max=11,
                rain_prob=10,
            )
        ],
        markets=[
            MarketMetricItem(code="USD", label="DOLAR", value_formatted="51,26 ₺", change_pct=0.05)
        ],
        fuels=[FuelPriceItem(label="BENZİN", price_formatted="76,80 ₺")],
    )

    class _FakeBriefScraper:
        async def fetch_morning_brief(self, **_kwargs: Any) -> MorningBriefPayload:
            return sample_brief

    class _FakeRenderer:
        async def render_morning_brief_story(
            self,
            _brief: MorningBriefPayload,
            output_path: Path,
        ) -> Path:
            return _write_tiny_image(output_path, ext=".png")

    notifier = DryRunTelegramNotifier()
    publisher = DryRunInstagramPublisher()

    monkeypatch.setattr(serverless_runner, "GaziantepMorningBriefScraper", _FakeBriefScraper)
    monkeypatch.setattr(serverless_runner, "PlaywrightCardRenderer", _FakeRenderer)
    monkeypatch.setattr(serverless_runner, "create_telegram_notifier", lambda _s: notifier)
    monkeypatch.setattr(serverless_runner, "create_instagram_publisher", lambda _s: publisher)

    # First run publishes Story and sends Telegram summary
    await serverless_runner.cmd_morning_brief(tmp_path)
    assert len(publisher.published_history) == 1
    assert publisher.published_history[0]["is_story"] is True
    assert len(notifier.status_messages) == 1
    assert "Günaydın Şahinbey Hikayesi Otomatik Yayınlandı" in notifier.status_messages[0]
    assert "51,26 ₺" in notifier.status_messages[0]

    # Second run on the same day is skipped via daily marker!
    await serverless_runner.cmd_morning_brief(tmp_path)
    assert len(publisher.published_history) == 1
    assert len(notifier.status_messages) == 1
