"""Turkish-aware Geographic Relevance Filter and Neighborhood Coordinate Extractor."""

import re
from dataclasses import dataclass, field
from typing import Literal

from newsroom.core.config import NeighborhoodConfig, TenantProfile

GeoScope = Literal[
    "PRIMARY_DISTRICT",
    "CITY_WIDE",
    "SECONDARY_DISTRICT",
    "NATIONAL_CRITICAL",
    "IRRELEVANT",
]

# High-impact nationwide emergencies & macro shocks that every Turkish local page covers
# (major earthquakes >= 5.0, war/mobilization, terror attacks, national mourning, macro shocks).
# Ordinary Istanbul/Ankara traffic, crime, or politics MUST NOT match here.
NATIONAL_CRITICAL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "deprem",
        re.compile(
            r"(?:(?:\b[5-9](?:[.,]\d)?\b.{0,28}deprem)|(?:deprem.{0,28}\b[5-9](?:[.,]\d)?\b)"
            r"|büyük\s+deprem|şiddetli\s+deprem|tsunami\s+uyarısı|deprem\s+fırtınası)"
        ),
    ),
    (
        "savaş/güvenlik",
        re.compile(
            r"(?:savaş\s+ilan|savaşa\s+girdi|seferberlik\s+ilan|olağanüstü\s+hal|\bohal\s+ilan"
            r"|terör\s+saldırısı|bombalı\s+saldırı|füze\s+saldırısı|hava\s+harekatı"
            r"|milli\s+yas\s+ilan|sokağa\s+çıkma\s+yasağı)"
        ),
    ),
    (
        "afet/ulusal-karar",
        re.compile(
            r"(?:sel\s+felaketi|orman\s+yangını.{0,30}tahliye"
            r"|asgari\s+ücret\s+(?:açıklandı|belli\s+oldu)"
            r"|merkez\s+bankası\s+faiz\s+kararı"
            r"|tüm\s+türkiye.{0,25}okullar\s+tatil)"
        ),
    ),
)

TR_LOWER_MAP = str.maketrans(
    {
        "İ": "i",
        "I": "ı",
        "Ğ": "ğ",
        "Ü": "ü",
        "Ş": "ş",
        "Ö": "ö",
        "Ç": "ç",
    }
)

# Generic Turkish nouns that also happen to be neighborhood names:
# require an explicit location cue (e.g. "Mahallesi", "Mah.", "Caddesi", "Sokağı")
# so words like "vatandaş", "güneş enerjisi", or "Cumhuriyet Başsavcılığı" don't false-match.
AMBIGUOUS_TOPONYMS: frozenset[str] = frozenset(
    {
        "vatan",
        "güneş",
        "konak",
        "cumhuriyet",
        "kurtuluş",
        "23 nisan",
    }
)

TOPONYM_CONTEXT_PATTERN = (
    r"(?:['’]\s*(?:ta|te|da|de|tan|ten|dan|den))?"
    r"\s+(?:mahallesi|mah\.?|mh\.?|caddesi|cad\.?|sokağı|sok\.?|bulvarı|bul\.?|kavşağı)"
)


def tr_lower(text: str) -> str:
    """Convert Turkish text to lowercase preserving dotted 'i' and dotless 'ı'."""
    normalized = text.replace("’", "'").replace("´", "'").replace("`", "'")
    return normalized.translate(TR_LOWER_MAP).lower()


def _normalize_hyphen_variants(text: str) -> str:
    """Normalize common Turkish place-name spelling variants (e.g. İbn-i Sina -> ibni sina)."""
    return re.sub(r"ibn-i\s+sina", "ibni sina", text)


@dataclass(frozen=True, slots=True)
class GeoMatchResult:
    """Structured geographic relevance decision and extracted coordinates."""

    is_relevant: bool
    scope: GeoScope
    district: str | None = None
    neighborhood: str | None = None
    latitude: float | None = None
    longitude: float | None = None
    matched_terms: list[str] = field(default_factory=list)


class GeoRelevanceFilter:
    """Profile-driven Turkish geo-filter mapping news prose to district & neighborhood coords."""

    def __init__(self, profile: TenantProfile) -> None:
        self.profile = profile
        self._city_name = profile.region.city
        self._primary_district = profile.region.primary_district
        self._center_lat = profile.region.center_coordinates.latitude
        self._center_lon = profile.region.center_coordinates.longitude

        self._city_pattern = self._build_word_pattern(tr_lower(self._city_name))
        self._primary_pattern = self._build_word_pattern(tr_lower(self._primary_district))
        self._secondary_patterns: list[tuple[str, re.Pattern[str]]] = [
            (dist, self._build_word_pattern(tr_lower(dist)))
            for dist in profile.region.secondary_districts
        ]
        self._neighborhood_patterns: list[tuple[NeighborhoodConfig, re.Pattern[str]]] = [
            (nh, self._build_neighborhood_pattern(nh.name)) for nh in profile.region.neighborhoods
        ]

    @staticmethod
    def _build_word_pattern(term_lower: str) -> re.Pattern[str]:
        escaped = re.escape(term_lower)
        # Allow Turkish apostrophe suffixes (e.g. "şahinbey'de", "gaziantep'in")
        # and common agglutinative forms without matching unrelated longer words.
        return re.compile(rf"(?<![a-zçğıöşü0-9]){escaped}(?:'[a-zçğıöşü]+|(?![a-zçğıöşü0-9]))")

    @classmethod
    def _build_neighborhood_pattern(cls, name: str) -> re.Pattern[str]:
        lower_name = _normalize_hyphen_variants(tr_lower(name))
        escaped = re.escape(lower_name)
        if lower_name in AMBIGUOUS_TOPONYMS:
            return re.compile(rf"(?<![a-zçğıöşü0-9]){escaped}{TOPONYM_CONTEXT_PATTERN}")
        return cls._build_word_pattern(lower_name)

    def evaluate(
        self,
        title: str,
        content: str = "",
        source_name: str = "",
    ) -> GeoMatchResult:
        """Classify geographic relevance and extract neighborhood coordinates if mentioned."""
        combined = _normalize_hyphen_variants(tr_lower(f"{title} {content}"))
        source_lower = tr_lower(source_name)
        matched_terms: list[str] = []

        # 1. Check specific primary-district neighborhoods first (highest precision!)
        for nh, pattern in self._neighborhood_patterns:
            if pattern.search(combined):
                matched_terms.append(nh.name)
                return GeoMatchResult(
                    is_relevant=True,
                    scope="PRIMARY_DISTRICT",
                    district=self._primary_district,
                    neighborhood=nh.name,
                    latitude=nh.latitude,
                    longitude=nh.longitude,
                    matched_terms=matched_terms,
                )

        # 2. Check explicit mention of the primary district (e.g. "Şahinbey" or municipal source)
        primary_lower = tr_lower(self._primary_district)
        if self._primary_pattern.search(combined) or primary_lower in source_lower:
            matched_terms.append(self._primary_district)
            return GeoMatchResult(
                is_relevant=True,
                scope="PRIMARY_DISTRICT",
                district=self._primary_district,
                neighborhood=None,
                latitude=self._center_lat,
                longitude=self._center_lon,
                matched_terms=matched_terms,
            )

        # 3. Check secondary districts within the same city (e.g. Şehitkamil, Nizip)
        for sec_name, sec_pattern in self._secondary_patterns:
            if sec_pattern.search(combined):
                matched_terms.append(sec_name)
                return GeoMatchResult(
                    is_relevant=True,
                    scope="SECONDARY_DISTRICT",
                    district=sec_name,
                    neighborhood=None,
                    latitude=self._center_lat,
                    longitude=self._center_lon,
                    matched_terms=matched_terms,
                )

        # 4. Check city-wide stories (e.g. Gaziantep public transit hike, Gaziantep FK, GASKİ)
        if self._city_pattern.search(combined) or "gaski" in combined or "gaziantep" in combined:
            matched_terms.append(self._city_name)
            return GeoMatchResult(
                is_relevant=True,
                scope="CITY_WIDE",
                district=self._city_name,
                neighborhood=None,
                latitude=self._center_lat,
                longitude=self._center_lon,
                matched_terms=matched_terms,
            )

        # 5. National critical emergency radar (major earthquakes, war/security, national shocks)
        for crisis_label, crisis_pattern in NATIONAL_CRITICAL_PATTERNS:
            if crisis_pattern.search(combined):
                return GeoMatchResult(
                    is_relevant=True,
                    scope="NATIONAL_CRITICAL",
                    district="Türkiye",
                    neighborhood=None,
                    latitude=None,
                    longitude=None,
                    matched_terms=[f"TÜRKİYE:{crisis_label}"],
                )

        # 6. Off-region routine national/world noise (ordinary Ankara/İstanbul/foreign news)
        return GeoMatchResult(
            is_relevant=False,
            scope="IRRELEVANT",
            matched_terms=[],
        )
