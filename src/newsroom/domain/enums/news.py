"""Domain enumerations matching the Newsroom ER diagram."""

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
    ECZANE = "ECZANE"
    BELEDIYE = "BELEDIYE"
    TRAFIK = "TRAFIK"
    EKONOMI = "EKONOMI"
    HAVA = "HAVA"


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
    PHARMACY_DUTY = "PHARMACY_DUTY"
    POWER_OUTAGE = "POWER_OUTAGE"
    INFOGRAPHIC = "INFOGRAPHIC"


class ApprovalStatus(StrEnum):
    """Human-in-the-loop or routine approval status of a generated post."""

    AUTO_APPROVED = "AUTO_APPROVED"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
