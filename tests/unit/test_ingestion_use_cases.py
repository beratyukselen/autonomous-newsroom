"""Unit tests for Phase 2 ingestion & daily routine card use cases."""

from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

from newsroom.application.dto.visual_cards import (
    BaseCardPayload,
    OutageBlockItem,
    PharmacyDutyPayload,
    PharmacyItem,
    UtilityOutagePayload,
)
from newsroom.application.use_cases import (
    GenerateDailyPharmacyCardUseCase,
    GenerateUtilityOutageCardUseCase,
    IngestNewsUseCase,
    build_article_scrapers_for_profile,
)
from newsroom.core.config import Settings
from newsroom.domain.interfaces.scrapers import ScrapedArticleData


class _InMemoryIngestionRepo:
    def __init__(self) -> None:
        self.sources: dict[str, UUID] = {}
        self.seen_external_ids: set[str] = set()

    async def sync_sources(self, source_configs: list[dict[str, Any]]) -> dict[str, UUID]:
        for cfg in source_configs:
            name = str(cfg["name"])
            self.sources.setdefault(name, uuid4())
        return dict(self.sources)

    async def insert_new_articles(
        self,
        source_ids: dict[str, UUID],
        articles: list[ScrapedArticleData],
    ) -> int:
        inserted = 0
        for art in articles:
            if art.source_name in source_ids and art.external_id not in self.seen_external_ids:
                self.seen_external_ids.add(art.external_id)
                inserted += 1
        return inserted


class _StubFeedScraper:
    def __init__(self, items: list[ScrapedArticleData]) -> None:
        self._items = items

    async def fetch_articles(self) -> list[ScrapedArticleData]:
        return list(self._items)


class _StubRenderer:
    def __init__(self) -> None:
        self.rendered_prefixes: list[str] = []

    async def render_card(
        self,
        payload: BaseCardPayload,
        output_dir: Path,
        filename_prefix: str,
    ) -> list[Path]:
        self.rendered_prefixes.append(filename_prefix)
        return [output_dir / f"{filename_prefix}.png"]


class _StubPharmacyScraper:
    async def fetch_duty_card(self, district: str = "ŞAHİNBEY") -> PharmacyDutyPayload:
        return PharmacyDutyPayload(
            district_title=district.upper(),
            duty_start_label="18 KASIM AKŞAMINDAN",
            duty_end_label="19 KASIM SABAHINA KADAR",
            pharmacies=[
                PharmacyItem(
                    name="ÖRNEK ECZANESİ",
                    address="Karataş Mah.",
                    phone="0 (342) 371-77-99",
                )
            ],
        )


class _StubOutageScraper:
    def __init__(self, has_outage: bool) -> None:
        self._has_outage = has_outage

    async def fetch_outage_card(self, district: str = "ŞAHİNBEY") -> UtilityOutagePayload | None:
        if not self._has_outage:
            return None
        return UtilityOutagePayload(
            utility_kind="SU",
            date_label="18 KASIM 2026",
            day_label="ÇARŞAMBA",
            source_name="GASKİ",
            outages=[
                OutageBlockItem(
                    time_range="09:00 - 15:00",
                    reason="ARIZA ONARIMI",
                    affected_streets="KARATAŞ MAH.",
                )
            ],
        )


def test_build_scrapers_from_sahinbey_profile() -> None:
    profile = Settings(active_profile="sahinbey").load_tenant_profile()
    scrapers = build_article_scrapers_for_profile(profile)
    # 7 RSS feeds + 1 Şahinbey Belediyesi HTML scraper = 8 active article scrapers
    assert len(scrapers) >= 7


async def test_ingest_news_use_case_is_idempotent() -> None:
    profile = Settings(active_profile="sahinbey").load_tenant_profile()
    repo = _InMemoryIngestionRepo()
    stub_items = [
        ScrapedArticleData(
            source_name="Gaziantep 27 Gazetesi",
            external_id="ext-001",
            url="https://www.gaziantep27.net/haber-1",
            title="Şahinbey'de Yeni Park",
            summary="Özet",
            content="Detaylı içerik",
        ),
        ScrapedArticleData(
            source_name="Gaziantep 27 Gazetesi",
            external_id="ext-002",
            url="https://www.gaziantep27.net/haber-2",
            title="Karataş'ta Trafik Düzenlemesi",
            summary="Özet",
            content="Detaylı içerik",
        ),
    ]
    use_case = IngestNewsUseCase(
        repository=repo,
        scrapers=[_StubFeedScraper(stub_items)],
    )

    first_run = await use_case.execute(profile)
    assert first_run.articles_fetched == 2
    assert first_run.articles_inserted == 2
    assert first_run.duplicates_skipped == 0

    second_run = await use_case.execute(profile)
    assert second_run.articles_fetched == 2
    assert second_run.articles_inserted == 0
    assert second_run.duplicates_skipped == 2


async def test_routine_pharmacy_and_outage_use_cases(tmp_path: Path) -> None:
    profile = Settings(active_profile="sahinbey").load_tenant_profile()
    renderer = _StubRenderer()

    pharmacy_uc = GenerateDailyPharmacyCardUseCase(
        scraper=_StubPharmacyScraper(),
        renderer=renderer,
    )
    pharmacy_paths = await pharmacy_uc.execute(profile, output_dir=tmp_path)
    assert len(pharmacy_paths) == 1
    assert "sahinbey_pharmacy_" in pharmacy_paths[0].name

    empty_outage_uc = GenerateUtilityOutageCardUseCase(
        scraper=_StubOutageScraper(has_outage=False),
        renderer=renderer,
    )
    assert await empty_outage_uc.execute(profile, output_dir=tmp_path) == []

    active_outage_uc = GenerateUtilityOutageCardUseCase(
        scraper=_StubOutageScraper(has_outage=True),
        renderer=renderer,
    )
    outage_paths = await active_outage_uc.execute(profile, output_dir=tmp_path)
    assert len(outage_paths) == 1
    assert "sahinbey_outage_su_" in outage_paths[0].name
