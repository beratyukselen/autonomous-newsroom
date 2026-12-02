"""Pure domain heuristics, Explore priority ranking, copyright guardrails, and daily quotas."""

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Protocol
from urllib.parse import urlparse

from newsroom.domain.enums import EventCategory

_TR_LOWER_MAP = str.maketrans(
    {"İ": "i", "I": "ı", "Ğ": "ğ", "Ü": "ü", "Ş": "ş", "Ö": "ö", "Ç": "ç"}
)

CATEGORY_KEYWORDS: tuple[tuple[EventCategory, tuple[str, ...]], ...] = (
    (EventCategory.VEFAT_TAZIYE, ("vefat", "cenaze", "şehit", "başımız sağ", "hayatını kaybetti")),
    (EventCategory.ECZANE, ("nöbetçi eczane", "eczacı odası", "eczaneler")),
    (EventCategory.ELEKTRIK, ("elektrik kesinti", "toroslar edaş", "enerjisa", "trafo")),
    (EventCategory.SU_KESINTISI, ("su kesinti", "gaski", "isale hattı")),
    (EventCategory.TRAFIK, ("trafik kazası", "zincirleme kaza", "çarpıştı", "devrildi", "kavşak")),
    (
        EventCategory.ASAYIS,
        (
            "silahlı",
            "bıçaklı",
            "gözaltı",
            "tutuklandı",
            "yangın",
            "kundakla",
            "polis",
            "cinayet",
            "gasp",
            "uyuşturucu",
            "kaçakçılık",
            "operasyon",
            "baskın",
            "kavga",
            "saldırı",
            "taciz",
            "cinsel",
            "fuhuş",
            "mühürlendi",
            "kapatma",
            "tarihi geçmiş",
            "müebbet",
            "hırsızlık",
            "dolandırıcılık",
            "skandal",
        ),
    ),
    (EventCategory.HAVA, ("meteoroloji", "dolu", "sağanak", "fırtına", "süper hücre", "kar yağ")),
    (EventCategory.SPOR, ("gaziantep fk", "stadyum", "süper lig", "teknik direktör", "maç")),
    (
        EventCategory.EKONOMI,
        ("zam geldi", "fiyat", "ücret", "bilet", "akaryakıt", "ekmek", "altın"),
    ),
)


def infer_initial_category(title: str, content: str = "") -> EventCategory:
    """Fast pure-domain category heuristic before LLM classification refines it."""
    text = f"{title} {content}".translate(_TR_LOWER_MAP).lower()
    for category, keywords in CATEGORY_KEYWORDS:
        if any(kw in text for kw in keywords):
            return category
    return EventCategory.BELEDIYE


_HIGH_VIRAL_EXPLORE_CUES: tuple[str, ...] = (
    "yangın",
    "cinayet",
    "öldü",
    "hayatını kaybetti",
    "yaralı",
    "silahlı",
    "bıçaklı",
    "patlama",
    "gözaltı",
    "tutuklandı",
    "müebbet",
    "gasp",
    "uyuşturucu",
    "kaçakçılık",
    "operasyon",
    "baskın",
    "saldırı",
    "cinsel",
    "taciz",
    "fuhuş",
    "skandal",
    "şok",
    "sokağa indi",
    "isyan",
    "tarihi geçmiş",
    "mühürlendi",
    "kapatma",
    "kavga",
    "zincirleme",
    "deprem",
    "savaş",
    "seferberlik",
)

_ROUTINE_PR_CUES: tuple[str, ...] = (
    "ziyaret",
    "makamında kabul",
    "ağırladı",
    "plaket",
    "sertifika",
    "eğitimi verildi",
    "iletişimi eğitimi",
    "kitap okuma yarışma",
    "yarışmasında yeni heyecan",
    "toplantısı yapıldı",
    "istişare toplantısı",
    "sempozyum",
    "hayırlı olsun",
    "teşekkür ziyaret",
)

_CITIZEN_IMPACT_BELEDIYE_CUES: tuple[str, ...] = (
    "destek",
    "yardım",
    "burs",
    "ücretsiz",
    "alt geçit",
    "köprülü kavşak",
    "tramvay",
    "kentsel dönüşüm",
    "sosyal konut",
    "açılıyor",
    "hizmete girdi",
)


def infer_initial_urgency(category: EventCategory, title: str, content: str = "") -> int:
    """Estimate initial 1-10 Instagram Explore urgency before LLM refinement.

    Prioritizes breaking public-safety, viral/shock local events, outages, traffic accidents,
    and cost-of-living news while demoting low-engagement routine protocol/PR visits.
    """
    text = f"{title} {content}".translate(_TR_LOWER_MAP).lower()
    has_viral_cue = any(cue in text for cue in _HIGH_VIRAL_EXPLORE_CUES)
    is_routine_pr = (not has_viral_cue) and any(cue in text for cue in _ROUTINE_PR_CUES)

    if is_routine_pr:
        return 3

    if category == EventCategory.ASAYIS:
        return 9 if has_viral_cue else 8
    if category == EventCategory.TRAFIK:
        return (
            9
            if any(k in text for k in ("öldü", "hayatını kaybetti", "zincirleme", "yaralı"))
            else 8
        )
    if category in {EventCategory.ELEKTRIK, EventCategory.SU_KESINTISI, EventCategory.HAVA}:
        return 8
    if category == EventCategory.EKONOMI:
        return (
            8 if any(k in text for k in ("zam", "fiyat", "bilet", "ekmek", "asgari ücret")) else 7
        )
    if category == EventCategory.VEFAT_TAZIYE:
        return 7
    if category == EventCategory.SPOR:
        return (
            7
            if any(k in text for k in ("gaziantep fk", "süper lig", "galibiyet", "transfer"))
            else 6
        )
    if category == EventCategory.BELEDIYE:
        if has_viral_cue:
            return 8
        if any(cue in text for cue in _CITIZEN_IMPACT_BELEDIYE_CUES):
            return 6
        return 5
    return 7 if has_viral_cue else 6


def is_article_fresh(
    published_at: datetime,
    *,
    now_utc: datetime | None = None,
    max_age_hours: float = 36.0,
) -> bool:
    """Return True only if `published_at` is within `max_age_hours` of current UTC time."""
    current = now_utc or datetime.now(UTC)
    if current.tzinfo is None:
        current = current.replace(tzinfo=UTC)
    pub = published_at if published_at.tzinfo is not None else published_at.replace(tzinfo=UTC)
    age = current - pub
    # Allow minor future timezone skew (+6h) while rejecting anything older than `max_age_hours`
    return timedelta(hours=-6) <= age <= timedelta(hours=max_age_hours)


def extract_source_key(*, url: str | None = None, source_name: str | None = None) -> str:
    """Normalize an article URL or source name into a canonical outlet key."""
    if url:
        host = (urlparse(url).hostname or "").lower().removeprefix("www.")
        if host and "news.google.com" not in host:
            # Collapse subdomains like yerel-haberler.haberturk.com -> haberturk.com
            parts = host.split(".")
            if len(parts) >= 3 and parts[-2] in {"com", "org", "net", "gov", "bel", "edu"}:
                return ".".join(parts[-3:])
            if len(parts) >= 2:
                return ".".join(parts[-2:])
            return host
    if source_name:
        return source_name.translate(_TR_LOWER_MAP).lower().strip()
    return "unknown"


class PublishingPolicyProtocol(Protocol):
    """Structural view of publishing policy settings without coupling domain to config."""

    max_daily_ai_posts: int
    include_daily_pharmacy: bool
    min_gap_minutes: int
    min_explore_urgency: int
    breaking_override_urgency: int
    max_per_category_per_day: int
    publish_slots: list[str]


@dataclass(frozen=True, slots=True)
class EditorialCandidate:
    """Lightweight representation of a candidate story for Explore ranking & quota gating."""

    cluster_id: str
    category: EventCategory
    urgency_score: int
    source_count: int = 1
    has_real_media: bool = False
    is_primary_district: bool = True
    has_neighborhood_match: bool = False
    is_utility_exempt: bool = False


@dataclass(frozen=True, slots=True)
class QuotaDecision:
    """Result of evaluating a story against daily quota, cooldown, and diversity rules."""

    allowed: bool
    explore_score: float
    is_breaking_override: bool
    reason: str
    next_slot_label: str | None = None


def compute_explore_score(candidate: EditorialCandidate) -> float:
    """Compute a 0-100 Instagram Explore potential score for a candidate event.

    Weights:
    - Editorial urgency (1-10): up to 50 points
    - Multi-source corroboration: +12 per extra outlet (capped at +24)
    - Authentic newsroom photo: +12 points
    - Primary district relevance (e.g. Şahinbey): +8 points
    - Specific neighborhood match (Karataş, Güneykent, etc.): +6 points
    """
    clamped_urgency = max(1, min(10, candidate.urgency_score))
    urgency_pts = clamped_urgency * 5.0
    corroboration_pts = min(max(candidate.source_count - 1, 0) * 12.0, 24.0)
    media_pts = 12.0 if candidate.has_real_media else 0.0
    district_pts = 8.0 if candidate.is_primary_district else 0.0
    neighborhood_pts = 6.0 if candidate.has_neighborhood_match else 0.0
    return round(
        min(100.0, urgency_pts + corroboration_pts + media_pts + district_pts + neighborhood_pts),
        1,
    )


def evaluate_daily_quota(
    candidate: EditorialCandidate,
    *,
    published_ai_today: int,
    category_counts_today: Mapping[EventCategory, int],
    minutes_since_last_post: float | None,
    policy: PublishingPolicyProtocol,
) -> QuotaDecision:
    """Evaluate whether a candidate may publish now under the 5 AI + 1 Pharmacy policy."""
    score = compute_explore_score(candidate)
    next_slot = (
        policy.publish_slots[published_ai_today]
        if published_ai_today < len(policy.publish_slots)
        else None
    )

    # 1. Fixed daily utility posts (e.g. Nöbetçi Eczaneler) are exempt from the 5 AI news cap
    if candidate.is_utility_exempt or (
        policy.include_daily_pharmacy and candidate.category == EventCategory.ECZANE
    ):
        return QuotaDecision(
            allowed=True,
            explore_score=score,
            is_breaking_override=False,
            reason="Sabit günlük kamu hizmeti kotadan muaftır (5 haber + 1 nöbetçi eczane).",
            next_slot_label=next_slot,
        )

    # 2. Breaking emergency override (urgency >= 9 bypasses daily cap & cooldown)
    if candidate.urgency_score >= policy.breaking_override_urgency:
        return QuotaDecision(
            allowed=True,
            explore_score=score,
            is_breaking_override=True,
            reason=(
                f"Acil durum istisnası (aciliyet={candidate.urgency_score}/10 >= "
                f"{policy.breaking_override_urgency}): günlük kota ve bekleme süresi aşıldı."
            ),
            next_slot_label="ACİL",
        )

    # 3. Minimum Explore urgency filter
    if candidate.urgency_score < policy.min_explore_urgency:
        return QuotaDecision(
            allowed=False,
            explore_score=score,
            is_breaking_override=False,
            reason=(
                f"Aciliyet puanı ({candidate.urgency_score}/10) keşfet eşiğinin "
                f"({policy.min_explore_urgency}/10) altında."
            ),
            next_slot_label=next_slot,
        )

    # 4. Daily AI post quota cap (default: 5 AI news posts/day)
    if published_ai_today >= policy.max_daily_ai_posts:
        return QuotaDecision(
            allowed=False,
            explore_score=score,
            is_breaking_override=False,
            reason=(
                f"Günlük AI haber kotası doldu ({published_ai_today}/{policy.max_daily_ai_posts})."
            ),
            next_slot_label=None,
        )

    # 5. Category diversity guard (default: max 2 posts of the same category per day)
    cat_count = category_counts_today.get(candidate.category, 0)
    if cat_count >= policy.max_per_category_per_day:
        return QuotaDecision(
            allowed=False,
            explore_score=score,
            is_breaking_override=False,
            reason=(
                f"{candidate.category.value} kategorisinde günlük çeşitlilik sınırına "
                f"ulaşıldı ({cat_count}/{policy.max_per_category_per_day})."
            ),
            next_slot_label=next_slot,
        )

    # 6. Anti-cannibalization cooldown gap (default: 120 min between posts)
    if minutes_since_last_post is not None and minutes_since_last_post < policy.min_gap_minutes:
        remaining = int(policy.min_gap_minutes - minutes_since_last_post)
        return QuotaDecision(
            allowed=False,
            explore_score=score,
            is_breaking_override=False,
            reason=(
                f"Keşfet soğuma süresi aktif (son paylaşımdan {int(minutes_since_last_post)} dk "
                f"geçti; kalan ~{remaining} dk)."
            ),
            next_slot_label=next_slot,
        )

    return QuotaDecision(
        allowed=True,
        explore_score=score,
        is_breaking_override=False,
        reason=(
            f"Kota uygun ({published_ai_today + 1}/{policy.max_daily_ai_posts}, "
            f"keşfet skoru={score}/100)."
        ),
        next_slot_label=next_slot,
    )


def rank_top_explore_candidates(
    candidates: Sequence[EditorialCandidate],
    *,
    max_slots: int = 5,
    max_per_category: int = 2,
    min_urgency: int = 5,
) -> list[tuple[EditorialCandidate, float]]:
    """Select up to `max_slots` highest-Explore stories while enforcing category diversity."""
    scored: list[tuple[EditorialCandidate, float]] = [
        (cand, compute_explore_score(cand))
        for cand in candidates
        if cand.urgency_score >= min_urgency or cand.is_utility_exempt
    ]
    scored.sort(
        key=lambda pair: (pair[1], pair[0].urgency_score, pair[0].source_count), reverse=True
    )

    selected: list[tuple[EditorialCandidate, float]] = []
    category_counts: Counter[EventCategory] = Counter()
    for cand, score in scored:
        if len(selected) >= max_slots:
            break
        if not cand.is_utility_exempt and category_counts[cand.category] >= max_per_category:
            continue
        selected.append((cand, score))
        if not cand.is_utility_exempt:
            category_counts[cand.category] += 1
    return selected


# ============================================================================
# Copyright Hygiene: Agency Photo Protection (Option B) & Source Attribution
# ============================================================================

OFFICIAL_SAFE_MEDIA_SUFFIXES: tuple[str, ...] = (
    ".bel.tr",
    ".gov.tr",
    "gaziantepeo.org.tr",
)

BLOCKED_AGENCY_MEDIA_DOMAINS: tuple[str, ...] = (
    "dha.com.tr",
    "aa.com.tr",
    "iha.com.tr",
    "anadoluajansi.com.tr",
)

PLACEHOLDER_LOGO_DOMAINS: tuple[str, ...] = (
    "news.google.com",
    "googleusercontent.com",
    "gstatic.com",
    "google.com",
    "ggpht.com",
    "gravatar.com",
)

PLACEHOLDER_LOGO_TOKENS: tuple[str, ...] = (
    "favicon",
    "/logo",
    "_logo",
    "-logo.",
    "logo.",
    "default-image",
    "default_image",
    "default.jpg",
    "default.png",
    "no-image",
    "noimage",
    "placeholder",
    "blank.",
    "spacer.",
    "avatar",
    "google_news",
    "googlenews",
)


def is_placeholder_or_logo_media(url: str) -> bool:
    """Return True if an image URL is a Google News icon, favicon, SVG, or generic site logo."""
    cleaned = url.strip()
    if not cleaned:
        return True
    parsed = urlparse(cleaned)
    host = (parsed.hostname or "").lower()
    lower_path = parsed.path.lower()
    lower_full = cleaned.lower()

    if any(host == dom or host.endswith(f".{dom}") for dom in PLACEHOLDER_LOGO_DOMAINS):
        return True
    if lower_path.endswith((".svg", ".ico", ".gif")):
        return True
    return any(tok in lower_full for tok in PLACEHOLDER_LOGO_TOKENS)


BLOCKED_AGENCY_URL_TOKENS: tuple[str, ...] = (
    "/dha/",
    "/iha/",
    "/aa/",
    "-dha-",
    "-iha-",
    "-aa-",
    "_dha_",
    "_iha_",
    "_aa_",
)

_AGENCY_SOURCE_RE = re.compile(
    r"(?<![a-zçğıöşü])(dha|iha|aa|demirören|ihlas\s+haber|anadolu\s+ajans[ıi])(?![a-zçğıöşü])",
    re.IGNORECASE,
)

_AGENCY_TEXT_CREDIT_RE = re.compile(
    r"(?:"
    r"\(\s*(?:AA|İHA|IHA|DHA)\s*\)"
    r"|\b(?:Anadolu\s+Ajansı|İhlas\s+Haber\s+Ajansı|Demirören\s+Haber\s+Ajansı)\b"
    r"|(?:Gaziantep|Şahinbey|Türkiye|İstanbul|Ankara)\s*[-–—]\s*(?:AA|İHA|IHA|DHA)\b"
    r"|Fotoğraf\s*:\s*(?:AA|İHA|IHA|DHA)\b"
    r"|/\s*(?:AA|İHA|IHA|DHA)\s*(?:$|\n)"
    r")",
    re.IGNORECASE,
)

_KNOWN_OUTLET_LABELS: tuple[tuple[str, str], ...] = (
    ("sahinbey.bel.tr", "Şahinbey Belediyesi"),
    ("gaski.gov.tr", "GASKİ"),
    ("gaziantepeo.org.tr", "Gaziantep Eczacı Odası"),
    ("gaziantep27.net", "Gaziantep 27"),
    ("gazianteppusula.com", "Gaziantep Pusula"),
    ("olaymedya.com", "Olay Medya"),
    ("telgraf.net", "Telgraf Gazetesi"),
    ("sondakika.com", "SonDakika.com"),
    ("haberturk.com", "Habertürk"),
    ("haberler.com", "Haberler.com"),
    ("dha.com.tr", "DHA"),
    ("haberdairesi.com", "Haber Dairesi"),
    ("aa.com.tr", "Anadolu Ajansı"),
    ("iha.com.tr", "İHA"),
)


def is_agency_protected_media(
    url: str,
    *,
    source_name: str = "",
    article_text: str = "",
) -> bool:
    """Return True if an external news photo likely belongs to AA, İHA, or DHA wire agencies.

    Official municipal and government domains (`.bel.tr`, `.gov.tr`, `gaziantepeo.org.tr`)
    are always allowed. When True, callers keep 100% of the news facts and swap only the
    background visual to our copyright-free AI / studio backdrop.
    """
    cleaned_url = url.strip()
    if not cleaned_url:
        return True

    parsed = urlparse(cleaned_url)
    host = (parsed.hostname or "").lower()
    lower_url = cleaned_url.lower()

    # Official public institutions are always copyright-safe
    if any(host == sfx.lstrip(".") or host.endswith(sfx) for sfx in OFFICIAL_SAFE_MEDIA_SUFFIXES):
        return False

    # 1. Explicit wire-agency CDN domains
    if any(host == dom or host.endswith(f".{dom}") for dom in BLOCKED_AGENCY_MEDIA_DOMAINS):
        return True

    # 2. Explicit agency folder/slug markers inside CDN URL path
    if any(token in lower_url for token in BLOCKED_AGENCY_URL_TOKENS):
        return True

    # 3. Source name itself is a wire agency (e.g. "DHA Şahinbey")
    src_lower = source_name.translate(_TR_LOWER_MAP).lower()
    if src_lower and _AGENCY_SOURCE_RE.search(src_lower):
        return True

    # 4. Article headline/body explicitly credits AA / İHA / DHA (e.g. "Gaziantep - DHA")
    return bool(article_text and _AGENCY_TEXT_CREDIT_RE.search(article_text))


def _normalize_source_label(
    *,
    source_name: str | None = None,
    url: str | None = None,
    title: str = "",
) -> str | None:
    """Resolve a clean, concise Turkish outlet label for Instagram `📰 Kaynak:` attribution."""
    # Prefer direct domain matching for exact publisher names
    if url:
        host = (urlparse(url).hostname or "").lower()
        for domain, label in _KNOWN_OUTLET_LABELS:
            if host == domain or host.endswith(f".{domain}"):
                return label

    # Google News RSS headlines end with " - Outlet Name"
    if (
        (url and "news.google.com" in url.lower())
        or (source_name and "google news" in source_name.lower())
    ) and " - " in title:
        candidate = title.rsplit(" - ", maxsplit=1)[1].strip()
        if 2 <= len(candidate) <= 45:
            return candidate

    if source_name:
        cleaned = source_name.strip()
        cleaned = re.sub(r"\s+Resmi\s+Duyurular$", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s+Basın\s+Bülteni\s+Akışı$", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*\(Google\s+News\)$", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s+Şahinbey$", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s+Yerel$", "", cleaned, flags=re.IGNORECASE)
        if cleaned and "google news" not in cleaned.lower():
            return cleaned

    if url:
        host = (urlparse(url).hostname or "").lower().removeprefix("www.")
        if host and "news.google.com" not in host:
            return host
    return None


def extract_source_labels(
    sources: Sequence[tuple[str | None, str | None, str]],
    *,
    max_labels: int = 3,
) -> list[str]:
    """Extract deduplicated outlet labels from `(source_name, url, title)` tuples."""
    labels: list[str] = []
    seen_lower: set[str] = set()
    for source_name, url, title in sources:
        label = _normalize_source_label(source_name=source_name, url=url, title=title)
        if not label:
            continue
        key = label.translate(_TR_LOWER_MAP).lower()
        if key not in seen_lower:
            seen_lower.add(key)
            labels.append(label)
        if len(labels) >= max_labels:
            break
    return labels


def append_source_attribution(caption: str, sources: Sequence[str]) -> str:
    """Append `📰 Kaynak: ...` right before trailing hashtags (idempotent)."""
    clean_caption = caption.strip()
    clean_sources = [s.strip() for s in sources if s and s.strip()]
    if not clean_sources or "kaynak:" in clean_caption.lower():
        return clean_caption

    credit_line = f"📰 Kaynak: {', '.join(clean_sources)}"

    # Insert cleanly above a trailing hashtag block if one exists
    parts = clean_caption.rsplit("\n\n", maxsplit=1)
    if len(parts) == 2 and parts[1].strip().startswith("#"):
        return f"{parts[0].rstrip()}\n\n{credit_line}\n\n{parts[1].strip()}"

    return f"{clean_caption}\n\n{credit_line}"
