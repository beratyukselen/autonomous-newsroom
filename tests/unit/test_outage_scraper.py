"""Unit tests for GaskiWaterOutageScraper and PowerOutageBulletinParser."""

from datetime import date

from newsroom.domain.enums import VisualTheme
from newsroom.infrastructure.scrapers import (
    GaskiWaterOutageScraper,
    PowerOutageBulletinParser,
)

GASKI_SEHITKAMIL_ONLY_HTML = """
<div class="col-sm-12">
  <div class="single-address-booking-wrapper">
    <div class="header-booking"><div class="name"><p>Planlı Su Kesintisi</p></div></div>
    <div class="body">
      <div class="address">
        Şebekemizde gerçekleştirilecek bakım ve onarım çalışmaları nedeniyle
        17.11.2026 günü 23 ile 18.11.2026 günü 07 arasında
        bölgenizde planlı su kesintisi yaşanacaktır.
      </div>
      <div class="number"><b>Kesinti Başlangıç Tarihi:</b> 17/11/2026 13:58</div>
    </div>
    <div class="footer">
      <b>Etkilenen Mahalle(ler);</b>
      <div class="category">DÜNDARLI MAH. (ŞEHİTKAMİL)</div>
      <div class="category">KARACAÖREN MAH. (ŞEHİTKAMİL)</div>
    </div>
  </div>
</div>
"""

GASKI_SAHINBEY_HTML = """
<div class="col-sm-12">
  <div class="single-address-booking-wrapper">
    <div class="header-booking"><div class="name"><p>Planlı Su Kesintisi</p></div></div>
    <div class="body">
      <div class="address">
        Şebekemizde gerçekleştirilecek bakım ve onarım çalışmaları nedeniyle
        18.11.2026 günü 9 ile 18.11.2026 günü 17 arasında
        bölgenizde planlı su kesintisi yaşanacaktır.
      </div>
    </div>
    <div class="footer">
      <div class="category">KARATAŞ MAH. (ŞAHİNBEY)</div>
      <div class="category">GÜNEYKENT MAH. (ŞAHİNBEY)</div>
      <div class="category">BATIKENT MAH. (ŞEHİTKAMİL)</div>
    </div>
  </div>
</div>
"""


def test_gaski_returns_none_when_only_sehitkamil_has_outage() -> None:
    scraper = GaskiWaterOutageScraper()
    result = scraper.parse_html(
        GASKI_SEHITKAMIL_ONLY_HTML,
        district="ŞAHİNBEY",
        reference_date=date(2026, 11, 18),
    )
    assert result is None

    # Verify the same HTML yields a card if queried for ŞEHİTKAMİL!
    sehitkamil_card = scraper.parse_html(
        GASKI_SEHITKAMIL_ONLY_HTML,
        district="ŞEHİTKAMİL",
        reference_date=date(2026, 11, 18),
    )
    assert sehitkamil_card is not None
    assert sehitkamil_card.outages[0].time_range == "23:00 - 07:00"
    assert "DÜNDARLI MAH." in sehitkamil_card.outages[0].affected_streets


def test_gaski_extracts_sahinbey_neighborhoods_and_ocean_theme() -> None:
    scraper = GaskiWaterOutageScraper()
    card = scraper.parse_html(
        GASKI_SAHINBEY_HTML,
        district="Şahinbey",
        reference_date=date(2026, 11, 18),
    )
    assert card is not None
    assert card.theme == VisualTheme.OCEAN_CIVIC
    assert card.utility_kind == "SU"
    assert card.source_name == "GASKİ"
    assert len(card.outages) == 1
    assert card.outages[0].time_range == "09:00 - 17:00"
    assert card.outages[0].affected_streets == "KARATAŞ MAH., GÜNEYKENT MAH."


def test_edas_bulletin_parser_extracts_sahinbey_and_skips_other_districts() -> None:
    bulletin = """
    ŞAHİNBEY İLÇESİ 09:00 - 17:00
    Kesinti Nedeni: Şebeke İyileştirme Çalışmaları
    Etkilenecek Cadde / Sokak: Karataş Mah. 103401 Nolu, 103404 Nolu Sokaklar

    ŞEHİTKAMİL İLÇESİ 10:00 - 14:00
    Kesinti Nedeni: Bakım Çalışması
    Etkilenecek Cadde / Sokak: İncilipınar Mah. 36001 Nolu Sokak

    ŞAHİNBEY 9.30 - 16.30
    Kesinti Nedeni: Yeni Bağlantı Çalışması
    Etkilenecek Cadde / Sokak: Güneykent Mah. Demokrasi Bulvarı
    """
    parser = PowerOutageBulletinParser()
    card = parser.parse_bulletin_text(
        bulletin,
        district="ŞAHİNBEY",
        reference_date=date(2026, 11, 18),
    )
    assert card is not None
    assert card.theme == VisualTheme.AMBER_UTILITY
    assert card.utility_kind == "ELEKTRİK"
    assert len(card.outages) == 2
    assert card.outages[0].time_range == "09:00 - 17:00"
    assert "KARATAŞ" in card.outages[0].affected_streets
    assert card.outages[1].time_range == "09:30 - 16:30"
