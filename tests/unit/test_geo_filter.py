"""Unit tests for Turkish GeoRelevanceFilter and neighborhood false-positive protection."""

from newsroom.core.config import Settings
from newsroom.infrastructure.ai import GeoRelevanceFilter


def _make_filter() -> GeoRelevanceFilter:
    profile = Settings(active_profile="sahinbey").load_tenant_profile()
    return GeoRelevanceFilter(profile)


def test_matches_sahinbey_neighborhood_with_apostrophe_and_coords() -> None:
    geo = _make_filter()
    res = geo.evaluate(
        title="Karataş'ta trafik kazası: 2 yaralı",
        content="Olay yerine ambulans sevk edildi.",
    )
    assert res.is_relevant is True
    assert res.scope == "PRIMARY_DISTRICT"
    assert res.district == "Şahinbey"
    assert res.neighborhood == "Karataş"
    assert res.latitude == 37.0185
    assert res.longitude == 37.3381


def test_handles_ibni_sina_hyphen_spelling_variant() -> None:
    geo = _make_filter()
    res = geo.evaluate(
        title="İbn-i Sina Mahallesi'nde yeni sağlık ocağı açıldı",
    )
    assert res.is_relevant is True
    assert res.neighborhood == "İbni Sina"


def test_prevents_false_positives_on_generic_turkish_nouns() -> None:
    geo = _make_filter()

    # "Vatandaş", "Güneş enerjisi", and "Cumhuriyet Başsavcılığı" must NOT match
    # Vatan, Güneş, or Cumhuriyet neighborhoods without location cues!
    res_vatandas = geo.evaluate(
        title="Ankara'da vatandaşlar güneş enerjisi desteği bekliyor",
        content="Cumhuriyet Başsavcılığı tarafından açıklama yapıldı.",
    )
    assert res_vatandas.is_relevant is False
    assert res_vatandas.scope == "IRRELEVANT"
    assert res_vatandas.neighborhood is None

    # WITH explicit "Mahallesi" cue, Güneş Mahallesi MUST match!
    res_gunes_mah = geo.evaluate(
        title="Güneş Mahallesi'nde elektrik kesintisi tepkisi",
    )
    assert res_gunes_mah.is_relevant is True
    assert res_gunes_mah.neighborhood == "Güneş"


def test_classifies_city_wide_and_secondary_districts() -> None:
    geo = _make_filter()

    city_res = geo.evaluate(
        title="Gaziantep'te toplu taşıma ücretlerine zam geldi",
        content="Tam bilet 45 TL oldu.",
    )
    assert city_res.is_relevant is True
    assert city_res.scope == "CITY_WIDE"
    assert city_res.district == "Gaziantep"

    sec_res = geo.evaluate(
        title="Şehitkamil'de fabrika yangını kontrol altına alındı",
    )
    assert sec_res.is_relevant is True
    assert sec_res.scope == "SECONDARY_DISTRICT"
    assert sec_res.district == "Şehitkamil"


def test_rejects_off_region_national_news() -> None:
    geo = _make_filter()
    res = geo.evaluate(
        title="Resmi Gazete'de yeni atama kararları yayımlandı",
        content="İstanbul ve İzmir'de yeni düzenlemeler yürürlüğe girdi.",
    )
    assert res.is_relevant is False
    assert res.scope == "IRRELEVANT"
