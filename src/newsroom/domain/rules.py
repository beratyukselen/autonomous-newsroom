"""Pure domain heuristics, Explore priority ranking, and daily publishing quota rules."""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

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
        ("silahlı", "bıçaklı", "gözaltı", "tutuklandı", "yangın", "kundakla", "polis", "cinayet"),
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
