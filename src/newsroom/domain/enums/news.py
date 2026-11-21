"""Domain enumerations matching the Newsroom ER diagram and Visual Engine."""

from enum import StrEnum


class SourceType(StrEnum):
    """Supported ingestion source types."""

    RSS = "RSS"
    SCRAPER = "SCRAPER"
    TELEGRAM = "TELEGRAM"
    API = "API"


class EventCategory(StrEnum):
    """News event categories for classification and analytics."""

    ASAYIS = "ASAYIS"
    ELEKTRIK = "ELEKTRIK"
    SU_KESINTISI = "SU_KESINTISI"
    ECZANE = "ECZANE"
    BELEDIYE = "BELEDIYE"
    TRAFIK = "TRAFIK"
    EKONOMI = "EKONOMI"
    HAVA = "HAVA"
    SPOR = "SPOR"
    VATANDAS_IHBAR = "VATANDAS_IHBAR"
    VEFAT_TAZIYE = "VEFAT_TAZIYE"


class ClusterStatus(StrEnum):
    """Lifecycle status of an event cluster."""

    NEW = "NEW"
    PROCESSING = "PROCESSING"
    PENDING_APPROVAL = "PENDING_APPROVAL"
    PUBLISHED = "PUBLISHED"
    REJECTED = "REJECTED"


class TemplateType(StrEnum):
    """Visual card template types rendered by Playwright."""

    BREAKING_NEWS = "BREAKING_NEWS"
    VIRAL_CAROUSEL = "VIRAL_CAROUSEL"
    PHARMACY_DUTY = "PHARMACY_DUTY"
    POWER_OUTAGE = "POWER_OUTAGE"
    COMPARISON_CARD = "COMPARISON_CARD"
    QUOTE_VOICE = "QUOTE_VOICE"
    MEMORIAL_CARD = "MEMORIAL_CARD"
    INFOGRAPHIC = "INFOGRAPHIC"


class VisualTheme(StrEnum):
    """Dynamic color palettes adaptable per news sentiment and category."""

    CRIMSON_ALERT = "CRIMSON_ALERT"  # Breaking news / crime (Red + Yellow)
    AMBER_UTILITY = "AMBER_UTILITY"  # Power outage / traffic warning (Amber + Black)
    OCEAN_CIVIC = "OCEAN_CIVIC"  # Water outage / weather radar (Sky Blue + Navy)
    EMERALD_GOOD = "EMERALD_GOOD"  # Municipal projects / good news (Emerald + Gold)
    NOIR_MEMORIAL = "NOIR_MEMORIAL"  # Condolence / sensitive tragedy (Charcoal + Silver)


class ApprovalStatus(StrEnum):
    """Human-in-the-loop or routine approval status of a generated post."""

    PENDING = "PENDING"
    SCHEDULED = "SCHEDULED"
    AUTO_APPROVED = "AUTO_APPROVED"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
