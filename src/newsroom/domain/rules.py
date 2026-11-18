"""Pure domain heuristics and Turkish case normalization helpers."""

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
