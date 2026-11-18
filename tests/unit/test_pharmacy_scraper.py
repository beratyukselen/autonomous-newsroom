"""Unit tests for Turkish text/phone normalizers and GaziantepPharmacyScraper."""

from datetime import date

import pytest

from newsroom.infrastructure.scrapers import (
    GaziantepPharmacyScraper,
    decode_turkish_html,
    normalize_gaziantep_phone,
    tr_upper,
)

SAMPLE_GEO_HTML = """
<table class="table table-bordered customTable">
  <tbody>
    <tr>
      <td colspan="12" class="ilce-baslik">
        ŞAHİNBEY NÖBETÇİ ECZANELER
        <small>
          <a href="https://www.gaziantepeo.org.tr/nobet-karti/filtrele?tarih=18.11.2026&bolge=1">
            YAZDIR
          </a>
        </small>
      </td>
    </tr>
    <tr>
      <td> Sümeyye Polat Eczanesi \t\t</td>
      <td>
        Eyüpoğlu Mahallesi Dr.Rauf Yılmazer Caddesi No:8A( Sevgi Hastanesi Yanı )
        / <b>ŞAHİNBEY</b><br />Telefon : 0553 765 40 18
      </td>
    </tr>
    <tr>
      <td> KESKİNÖZ ECZANESİ </td>
      <td>
        23 Nisan mah. Üniversite bulvarı. (Özel Kemal Bayındır Hastanesi Yanı )
        / <b>ŞAHİNBEY</b><br />Telefon : 360 90 30
      </td>
    </tr>
    <tr>
      <td> BOTAN ECZANESİ </td>
      <td>Güzelvadi Mh Cengiz Topel Cad. / <b>ŞAHİNBEY</b><br />Telefon : 03422720068</td>
    </tr>
    <tr>
      <td colspan="12" class="ilce-baslik">ŞEHİTKAMİL NÖBETÇİ ECZANELER</td>
    </tr>
    <tr>
      <td> İREM ECZANESİ </td>
      <td>
        Mücahitler Mah. Gazimuhtarpaşa Bul. No:5
        / <b>ŞEHİTKAMİL</b><br />Telefon : 0342 324 21 22
      </td>
    </tr>
  </tbody>
</table>
"""


def test_tr_upper_preserves_turkish_dotted_i() -> None:
    assert tr_upper("Sümeyye Polat Eczanesi") == "SÜMEYYE POLAT ECZANESİ"
    assert tr_upper("ışık ve iğne") == "IŞIK VE İĞNE"


def test_normalize_gaziantep_phone_variants() -> None:
    assert normalize_gaziantep_phone("360 90 30") == "0 (342) 360-90-30"
    assert normalize_gaziantep_phone("03422720068") == "0 (342) 272-00-68"
    assert normalize_gaziantep_phone("0533-494-76-83") == "0 (533) 494-76-83"
    assert normalize_gaziantep_phone("+90 549 132 47 46") == "0 (549) 132-47-46"


def test_decode_turkish_legacy_iso8859_9() -> None:
    original = "Şahinbey Belediyesi İmar Müdürlüğü"
    legacy_bytes = original.encode("windows-1254")
    decoded = decode_turkish_html(legacy_bytes, "text/html; charset=iso-8859-9")
    assert decoded == original


def test_pharmacy_scraper_parses_sahinbey_and_excludes_sehitkamil() -> None:
    scraper = GaziantepPharmacyScraper()
    payload = scraper.parse_html(SAMPLE_GEO_HTML, district="Şahinbey")

    assert payload.district_title == "ŞAHİNBEY"
    assert payload.duty_start_label == "18 KASIM 2026 ÇARŞAMBA AKŞAMINDAN"
    assert payload.duty_end_label == "19 KASIM 2026 PERŞEMBE SABAHINA KADAR"
    assert len(payload.pharmacies) == 3

    assert payload.pharmacies[0].name == "SÜMEYYE POLAT ECZANESİ"
    assert payload.pharmacies[0].phone == "0 (553) 765-40-18"
    assert "ŞAHİNBEY" not in payload.pharmacies[0].address
    assert "(Sevgi Hastanesi Yanı)" in payload.pharmacies[0].address

    # 7-digit local number automatically receives (342) area code!
    assert payload.pharmacies[1].phone == "0 (342) 360-90-30"
    assert payload.pharmacies[2].phone == "0 (342) 272-00-68"


def test_pharmacy_scraper_raises_when_district_missing() -> None:
    scraper = GaziantepPharmacyScraper()
    with pytest.raises(ValueError, match="No on-duty pharmacies"):
        scraper.parse_html(SAMPLE_GEO_HTML, district="KARKAMIŞ", fallback_date=date(2026, 11, 18))
