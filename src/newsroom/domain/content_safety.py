"""Meta/Instagram Community Guidelines Content Safety Shield & Turkish Journalistic Sanitizer.

Implements a two-tier editorial safety policy tailored to Instagram's automated OCR + caption
moderation systems:

1. **Zero-Tolerance Hard Block (`BLOCK`)**: Immediately drops stories involving suicide/self-harm,
   sexual violence/CSAM/explicit content, extreme graphic gore, or terrorism propaganda —
   categories where even asterisk censorship (`intih*r`) triggers Community Guidelines strikes
   and account suspension.
2. **Neutral Journalistic Sanitization (`SANITIZE`)**: Rewrites Meta-flagged crime, regulated-goods
   (drugs, firearms, illegal gambling), and violent-death vocabulary into clean, neutral Turkish
   newsroom phrasing across card headlines (OCR protection), captions, hashtags, and GenAI prompts.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

SafetyAction = Literal["ALLOW", "SANITIZE", "BLOCK"]

_TR_LOWER_MAP = str.maketrans(
    {"İ": "i", "I": "ı", "Ğ": "ğ", "Ü": "ü", "Ş": "ş", "Ö": "ö", "Ç": "ç"}
)
_TR_UPPER_MAP = str.maketrans(
    {"i": "İ", "ı": "I", "ğ": "Ğ", "ü": "Ü", "ş": "Ş", "ö": "Ö", "ç": "Ç"}
)


def _tr_lower(text: str) -> str:
    return text.translate(_TR_LOWER_MAP).lower()


def _tr_upper(text: str) -> str:
    return text.translate(_TR_UPPER_MAP).upper()


def _tr_capitalize_words(text: str) -> str:
    return " ".join((_tr_upper(w[0]) + _tr_lower(w[1:])) if w else "" for w in text.split(" "))


def _tr_capitalize_sentence(text: str) -> str:
    if not text:
        return text
    return _tr_upper(text[0]) + text[1:]


def _match_case(original: str, replacement: str) -> str:
    """Preserve ALL CAPS, Title Case, or Sentence Case in Turkish replacements."""
    alpha_chars = [ch for ch in original if ch.isalpha()]
    if not alpha_chars:
        return replacement
    if all(ch.isupper() for ch in alpha_chars):
        return _tr_upper(replacement)
    words = [w for w in original.split() if any(c.isalpha() for c in w)]
    if len(words) >= 2 and all(w[0].isupper() for w in words):
        return _tr_capitalize_words(replacement)
    if original[0].isupper():
        return _tr_capitalize_sentence(replacement)
    return replacement


@dataclass(frozen=True, slots=True)
class ContentSafetyVerdict:
    """Result of evaluating raw or generated editorial text against Instagram safety rules."""

    action: SafetyAction
    categories: tuple[str, ...] = ()
    matched_terms: tuple[str, ...] = ()
    reason: str | None = None

    @property
    def is_blocked(self) -> bool:
        return self.action == "BLOCK"


@dataclass(frozen=True, slots=True)
class SanitizedTextResult:
    """Outcome of running deterministic Turkish journalistic sanitization on a text string."""

    text: str
    replacements: tuple[str, ...] = ()

    @property
    def was_modified(self) -> bool:
        return bool(self.replacements)


# ---------------------------------------------------------------------------
# Tier 1: Zero-Tolerance Hard-Block Patterns (Instagram Account-Ban Risks)
# ---------------------------------------------------------------------------

_HARD_BLOCK_PATTERNS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    (
        "SUICIDE_SELF_HARM",
        "İntihar veya kendine zarar verme içeriği (Instagram sıfır tolerans ihlali)",
        re.compile(
            r"(?:"
            r"\bintih[a\*@.]r\w*"
            r"|\böz\s*kıyım\w*"
            r"|\bcanına\s+kıy\w*"
            r"|\bkendini\s+(?:astı|asarak|asmış|asmaya|asıp|öldür\w*|vurdu|yaktı|yakarak)"
            r"|\bkendine\s+zarar\s+ver\w*"
            r"|\byaşamına\s+son\s+ver\w*"
            r"|\bhayatına\s+son\s+ver\w*"
            r"|\bbilek(?:lerin)?i\s+kes\w*"
            r"|\b(?:köprüden|binadan|balkondan|çatıdan|üst\s+geçitten|kattan)\s+"
            r"(?:atladı|atlayarak|atlayıp|atlamak\s+istedi|atlamaya\s+kalk\w*)"
            r")",
            re.IGNORECASE,
        ),
    ),
    (
        "SEXUAL_VIOLENCE_EXPLICIT",
        "Cinsel şiddet, çocuk istismarı veya müstehcen içerik (Instagram sıfır tolerans ihlali)",
        re.compile(
            r"(?:"
            r"\bt[e\*@.]cavüz\w*"
            r"|\bcinsel\s+(?:istismar|saldırı|ilişki|taciz)\w*"
            r"|\bçocuk\s+istismar\w*"
            r"|\bpedofil\w*"
            r"|\bensest\b"
            r"|\bfuhuş\w*"
            r"|\bporno\w*"
            r"|\bmüstehcen\w*"
            r")",
            re.IGNORECASE,
        ),
    ),
    (
        "GRAPHIC_GORE_TERROR",
        "Aşırı vahşet veya terör propagandası içeriği (Instagram topluluk kuralı ihlali)",
        re.compile(
            r"(?:"
            r"\bkafasını\s+kes\w*"
            r"|\bboğazını\s+kes\w*"
            r"|\bparçalayarak\s+öldür\w*"
            r"|\bişkence\s+ed(?:erek|ip|ildi|en)\b"
            r"|\bcanlı\s+bomba\w*"
            r"|\bterör\s+propaganda\w*"
            r")",
            re.IGNORECASE,
        ),
    ),
)

# ---------------------------------------------------------------------------
# Tier 2: Meta-Safe Neutral Turkish Journalistic Lexicon (Longest-Phrase First)
# ---------------------------------------------------------------------------

_SANITIZE_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    # Drugs & Regulated Substances
    ("uyuşturucu", re.compile(r"\buyuşturucu\s+maddeden\b", re.IGNORECASE), "yasaklı maddeden"),
    ("uyuşturucu", re.compile(r"\buyuşturucu\s+maddeye\b", re.IGNORECASE), "yasaklı maddeye"),
    ("uyuşturucu", re.compile(r"\buyuşturucu\s+maddeyi\b", re.IGNORECASE), "yasaklı maddeyi"),
    ("uyuşturucu", re.compile(r"\buyuşturucu\s+maddenin\b", re.IGNORECASE), "yasaklı maddenin"),
    ("uyuşturucu", re.compile(r"\buyuşturucu\s+maddeler\w*\b", re.IGNORECASE), "yasaklı maddeler"),
    ("uyuşturucu", re.compile(r"\buyuşturucu\s+madde\w*\b", re.IGNORECASE), "yasaklı madde"),
    ("uyuşturucu", re.compile(r"\buyuşturucudan\b", re.IGNORECASE), "yasaklı maddeden"),
    ("uyuşturucu", re.compile(r"\buyuşturucuya\b", re.IGNORECASE), "yasaklı maddeye"),
    ("uyuşturucu", re.compile(r"\buyuşturucuyu\b", re.IGNORECASE), "yasaklı maddeyi"),
    ("uyuşturucu", re.compile(r"\buyuşturucunun\b", re.IGNORECASE), "yasaklı maddenin"),
    ("uyuşturucu", re.compile(r"\buyuşturucuyla\b", re.IGNORECASE), "yasaklı maddeyle"),
    ("uyuşturucu", re.compile(r"\buyuşturucu\w*\b", re.IGNORECASE), "yasaklı madde"),
    (
        "yasaklı madde",
        re.compile(
            r"\b(?:metamfetamin|eroin|kokain|esrar|bonzai|skank|skunk|captagon|ekstazi)\w*\b",
            re.IGNORECASE,
        ),
        "yasaklı madde",
    ),
    ("torbacı", re.compile(r"\btorbacılar\w*\b", re.IGNORECASE), "şüpheliler"),
    ("torbacı", re.compile(r"\btorbacı\w*\b", re.IGNORECASE), "şüpheli"),
    ("zehir taciri", re.compile(r"\bzehir\s+tacirleri\w*\b", re.IGNORECASE), "şüpheliler"),
    ("zehir taciri", re.compile(r"\bzehir\s+taciri\w*\b", re.IGNORECASE), "şüpheli"),
    # Online Gambling / Illegal Betting
    (
        "yasa dışı bahis",
        re.compile(r"\byasa\s*dışı\s+bahis\w*\b", re.IGNORECASE),
        "izinsiz bahis",
    ),
    ("kumarhane", re.compile(r"\bkumarhane\w*\b", re.IGNORECASE), "izinsiz oyun mekanı"),
    ("kumar", re.compile(r"\bkumar\b", re.IGNORECASE), "izinsiz oyun"),
    # Homicide & Violent Death -> Neutral Judicial Language
    (
        "kadın cinayeti",
        re.compile(r"\bkadın\s+cinayetinde\b", re.IGNORECASE),
        "acı olayda",
    ),
    (
        "kadın cinayeti",
        re.compile(r"\bkadın\s+cinayeti\w*\b", re.IGNORECASE),
        "acı olay",
    ),
    (
        "cinayet",
        re.compile(r"\bcinayet\s+davasında\b", re.IGNORECASE),
        "ağır ceza davasında",
    ),
    ("cinayet", re.compile(r"\bcinayet\s+davası\w*\b", re.IGNORECASE), "ağır ceza davası"),
    (
        "cinayet",
        re.compile(r"\bcinayet\s+(?:şüphelisi|zanlısı)\w*\b", re.IGNORECASE),
        "olay şüphelisi",
    ),
    ("cinayet", re.compile(r"\bcinayette\b", re.IGNORECASE), "ağır olayda"),
    ("cinayet", re.compile(r"\bcinayetten\b", re.IGNORECASE), "ağır olaydan"),
    ("cinayet", re.compile(r"\bcinayetin\b", re.IGNORECASE), "ağır olayın"),
    ("cinayet", re.compile(r"\bcinayeti\b", re.IGNORECASE), "ağır olayı"),
    ("cinayet", re.compile(r"\bcinayet\w*\b", re.IGNORECASE), "ağır olay"),
    (
        "öldürüldü",
        re.compile(r"\btarafından\s+öldürüldü\b", re.IGNORECASE),
        "saldırısı sonucu yaşamını yitirdi",
    ),
    ("öldürüldü", re.compile(r"\böldürüldüğü\b", re.IGNORECASE), "yaşamını yitirdiği"),
    ("öldürüldü", re.compile(r"\böldürülen\b", re.IGNORECASE), "yaşamını yitiren"),
    ("öldürüldü", re.compile(r"\böldürüldü\w*\b", re.IGNORECASE), "yaşamını yitirdi"),
    (
        "öldürdü",
        re.compile(r"\böldürdüğü\b", re.IGNORECASE),
        "yaşamını yitirmesine yol açtığı",
    ),
    (
        "öldürdü",
        re.compile(r"\böldürdü\w*\b", re.IGNORECASE),
        "hayatını kaybetmesine neden oldu",
    ),
    ("katletti", re.compile(r"\bkatledildi\w*\b", re.IGNORECASE), "yaşamını yitirdi"),
    (
        "katletti",
        re.compile(r"\bkatletti\w*\b", re.IGNORECASE),
        "hayatını kaybetmesine neden oldu",
    ),
    ("katliam", re.compile(r"\bkatliam\w*\b", re.IGNORECASE), "feci olay"),
    (
        "silah",
        re.compile(r"\bsilahla\s+vurulmuş\s+halde\s+ölü\s+bulundu\w*\b", re.IGNORECASE),
        "ateşli olayda yaşamını yitirmiş halde bulundu",
    ),
    (
        "ölü bulundu",
        re.compile(r"\bölü\s+bulundu\w*\b", re.IGNORECASE),
        "hayatını kaybetmiş halde bulundu",
    ),
    ("ceset", re.compile(r"\bcesed(?:i|ini|ine|inde)\b", re.IGNORECASE), "naaşı"),
    ("ceset", re.compile(r"\bceset\w*\b", re.IGNORECASE), "yaşamını yitiren şahıs"),
    ("kan gölü", re.compile(r"\bkan\s+gölüne\b", re.IGNORECASE), "feci manzaraya"),
    ("kan gölü", re.compile(r"\bkan\s+gölü\w*\b", re.IGNORECASE), "feci manzara"),
    ("kanlar içinde", re.compile(r"\bkanlar\s+içinde\b", re.IGNORECASE), "ağır yaralı halde"),
    # Knives & Firearms -> Neutral Law-Enforcement Terms
    ("bıçak", re.compile(r"\bbıçaklayarak\b", re.IGNORECASE), "kesici aletle yaralayarak"),
    ("bıçak", re.compile(r"\bbıçaklayıp\b", re.IGNORECASE), "kesici aletle yaralayıp"),
    ("bıçak", re.compile(r"\bbıçaklanan\b", re.IGNORECASE), "kesici aletle yaralanan"),
    ("bıçak", re.compile(r"\bbıçaklandı\w*\b", re.IGNORECASE), "kesici aletle yaralandı"),
    ("bıçak", re.compile(r"\bbıçakladı\w*\b", re.IGNORECASE), "kesici aletle yaraladı"),
    ("bıçak", re.compile(r"\bbıçaklı\b", re.IGNORECASE), "kesici aletli"),
    ("bıçak", re.compile(r"\bbıçağı\b", re.IGNORECASE), "kesici aleti"),
    ("bıçak", re.compile(r"\bbıçakla\b", re.IGNORECASE), "kesici aletle"),
    ("bıçak", re.compile(r"\bbıçak\w*\b", re.IGNORECASE), "kesici alet"),
    (
        "silah",
        re.compile(r"\bsilahla\s+vurulmuş\b", re.IGNORECASE),
        "ateşli olayda yaralanmış",
    ),
    (
        "silah",
        re.compile(r"\bsilahla\s+vuruldu\w*\b", re.IGNORECASE),
        "ateşli olayda yaralandı",
    ),
    ("silah", re.compile(r"\bsilahla\s+vurdu\w*\b", re.IGNORECASE), "ateş açtı"),
    (
        "silah",
        re.compile(r"\b(?:kurşun\s+yağdırdı|silahla\s+taradı|kurşunladı)\w*\b", re.IGNORECASE),
        "ateş açtı",
    ),
    ("silah", re.compile(r"\bsilahlı\s+saldırıda\b", re.IGNORECASE), "ateşli olayda"),
    ("silah", re.compile(r"\bsilahlı\s+saldırı\w*\b", re.IGNORECASE), "ateşli olay"),
    ("silah", re.compile(r"\bsilahlı\s+kavga\w*\b", re.IGNORECASE), "ağır asayiş olayı"),
    ("silah", re.compile(r"\bsilahlı\s+çatışma\w*\b", re.IGNORECASE), "asayiş olayı"),
    (
        "silah",
        re.compile(
            r"\b(?:pompalı\s+tüfek|av\s+tüfeği|tüfek|tabanca|kalaşnikof)\w*\b", re.IGNORECASE
        ),
        "ruhsatsız materyal",
    ),
    ("silah", re.compile(r"\bsilahla\b", re.IGNORECASE), "ateşli materyalle"),
    ("silah", re.compile(r"\bsilahlı\b", re.IGNORECASE), "asayiş içerikli"),
    ("silah", re.compile(r"\bsilah\w*\b", re.IGNORECASE), "suç unsuru"),
    # Mild non-sexual harassment wording cleanup
    ("taciz", re.compile(r"\btaciz\w*\b", re.IGNORECASE), "uygunsuz davranış"),
)

_BANNED_HASHTAG_STEMS: tuple[str, ...] = (
    "intihar",
    "cinayet",
    "öldü",
    "olum",
    "ölüm",
    "ceset",
    "katliam",
    "uyuşturucu",
    "uyusturucu",
    "esrar",
    "eroin",
    "metamfetamin",
    "bonzai",
    "kokain",
    "silah",
    "bıçak",
    "bicak",
    "tabanca",
    "tüfek",
    "tufek",
    "tecavüz",
    "tecavuz",
    "taciz",
    "cinsel",
    "fuhuş",
    "fuhus",
    "bahis",
    "kumar",
    "terör",
    "teror",
    "vahşet",
    "vahset",
)

_UNSAFE_IMAGE_PROMPT_RE = re.compile(
    r"\b(?:blood|bloody|gore|corpse|dead\s+body|suicide|hanging|self[\s-]*harm|"
    r"gun|pistol|rifle|firearm|shooting|bullet|knife|stabbing|blade|weapon|"
    r"drug|drugs|cocaine|heroin|marijuana|cannabis|meth|pills|syringe|"
    r"murder|killing|homicide|sexual|rape|assault|torture|beheading)\b",
    re.IGNORECASE,
)

SAFE_ASAYIS_IMAGE_PROMPT = (
    "Photorealistic 35mm documentary night street photograph in Gaziantep Turkey, "
    "distant blue and red police patrol lights softly reflecting on wet urban asphalt "
    "near a modern municipal courthouse and boulevard, calm editorial photojournalism "
    "atmosphere, no people injured, no weapons, no blood, no text, no words, no logos, "
    "no watermark."
)


def evaluate_content_safety(text: str) -> ContentSafetyVerdict:
    """Evaluate raw or produced text against Instagram Zero-Tolerance & Sensitive rules."""
    cleaned = text.strip()
    if not cleaned:
        return ContentSafetyVerdict(action="ALLOW")

    lowered = _tr_lower(cleaned)
    blocked_cats: list[str] = []
    blocked_terms: list[str] = []
    reasons: list[str] = []

    for category, reason_msg, pattern in _HARD_BLOCK_PATTERNS:
        matches = pattern.findall(lowered)
        if matches:
            blocked_cats.append(category)
            reasons.append(reason_msg)
            for m in matches[:3]:
                token = m if isinstance(m, str) else " ".join(x for x in m if x)
                if token and token not in blocked_terms:
                    blocked_terms.append(token)

    if blocked_cats:
        return ContentSafetyVerdict(
            action="BLOCK",
            categories=tuple(blocked_cats),
            matched_terms=tuple(blocked_terms),
            reason="; ".join(reasons),
        )

    soft_terms: list[str] = []
    for label, pattern, _ in _SANITIZE_RULES:
        if pattern.search(lowered) and label not in soft_terms:
            soft_terms.append(label)

    if soft_terms:
        return ContentSafetyVerdict(
            action="SANITIZE",
            categories=("SENSITIVE_CRIME_OR_REGULATED",),
            matched_terms=tuple(soft_terms),
            reason="Meta topluluk kurallarına uygun nötr gazetecilik dili uygulanacak.",
        )
    return ContentSafetyVerdict(action="ALLOW")


def sanitize_text_for_instagram(text: str) -> SanitizedTextResult:
    """Rewrite Meta-flagged vocabulary into neutral Turkish journalistic prose (case-preserving)."""
    if not text or not text.strip():
        return SanitizedTextResult(text=text)

    updated = text
    applied: list[str] = []
    for label, pattern, replacement in _SANITIZE_RULES:

        def _replace(match: re.Match[str], repl: str = replacement) -> str:
            return _match_case(match.group(0), repl)

        new_text, count = pattern.subn(_replace, updated)
        if count > 0:
            updated = new_text
            entry = f"{label} → {replacement}"
            if entry not in applied:
                applied.append(entry)

    return SanitizedTextResult(text=updated, replacements=tuple(applied))


def sanitize_hashtags_for_instagram(hashtags: list[str]) -> tuple[list[str], tuple[str, ...]]:
    """Drop any Instagram-risky hashtags while preserving clean local discovery tags."""
    safe: list[str] = []
    removed: list[str] = []
    for raw in hashtags:
        tag = raw.strip()
        if not tag:
            continue
        low = _tr_lower(tag).lstrip("#")
        if any(stem in low for stem in _BANNED_HASHTAG_STEMS):
            removed.append(tag)
            continue
        safe.append(tag)
    return safe, tuple(removed)


def sanitize_caption_for_instagram(caption: str) -> SanitizedTextResult:
    """Sanitize both prose paragraphs and trailing hashtag lines of an Instagram caption."""
    if not caption or not caption.strip():
        return SanitizedTextResult(text=caption)

    lines = caption.splitlines()
    out_lines: list[str] = []
    applied: list[str] = []

    for line in lines:
        stripped = line.strip()
        if stripped and all(tok.startswith("#") for tok in stripped.split()):
            kept_tags, dropped = sanitize_hashtags_for_instagram(stripped.split())
            for tag in dropped:
                note = f"hashtag silindi: {tag}"
                if note not in applied:
                    applied.append(note)
            if kept_tags:
                out_lines.append(" ".join(kept_tags))
        else:
            res = sanitize_text_for_instagram(line)
            out_lines.append(res.text)
            for item in res.replacements:
                if item not in applied:
                    applied.append(item)

    cleaned = "\n".join(out_lines).strip()
    return SanitizedTextResult(text=cleaned, replacements=tuple(applied))


def sanitize_image_prompt_for_instagram(prompt: str | None) -> str | None:
    """Ensure GenAI background prompts never depict blood, weapons, drugs, or self-harm."""
    if not prompt or not prompt.strip():
        return prompt
    if _UNSAFE_IMAGE_PROMPT_RE.search(prompt) or evaluate_content_safety(prompt).action != "ALLOW":
        return SAFE_ASAYIS_IMAGE_PROMPT
    return prompt
