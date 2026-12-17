"""Pydantic DTO contracts and theme palettes for the Composable Visual Card Engine."""

from typing import Literal

from pydantic import BaseModel, Field

from newsroom.domain.enums import TemplateType, VisualTheme


class ThemePalette(BaseModel):
    """CSS color tokens injected into Jinja2 card templates."""

    primary: str
    accent: str
    dark_bg: str
    surface_bg: str
    badge_text: str = "#FFFFFF"


THEME_PALETTES: dict[VisualTheme, ThemePalette] = {
    VisualTheme.CRIMSON_ALERT: ThemePalette(
        primary="#DC141E",
        accent="#FFD600",
        dark_bg="#0A0D14",
        surface_bg="#141923",
    ),
    VisualTheme.AMBER_UTILITY: ThemePalette(
        primary="#D92D20",
        accent="#FACC15",
        dark_bg="#0C0F16",
        surface_bg="#181D27",
    ),
    VisualTheme.OCEAN_CIVIC: ThemePalette(
        primary="#0284C7",
        accent="#38BDF8",
        dark_bg="#08121E",
        surface_bg="#0F2135",
    ),
    VisualTheme.EMERALD_GOOD: ThemePalette(
        primary="#059669",
        accent="#FDE047",
        dark_bg="#071510",
        surface_bg="#102820",
    ),
    VisualTheme.NOIR_MEMORIAL: ThemePalette(
        primary="#27272A",
        accent="#E4E4E7",
        dark_bg="#09090B",
        surface_bg="#18181B",
    ),
}


class BaseCardPayload(BaseModel):
    """Shared brand and layout metadata across all 1080x1350 visual templates."""

    template_type: TemplateType
    theme: VisualTheme = VisualTheme.CRIMSON_ALERT
    brand_name: str = "ŞAHİNBEY SON DAKİKA"
    instagram_handle: str = "@sahinbeysondakika"
    location_badge: str | None = "GAZİANTEP / ŞAHİNBEY"
    logo_path: str = "assets/logo.jpg"

    @property
    def palette(self) -> ThemePalette:
        """Return resolved color tokens for the card's active theme."""
        return THEME_PALETTES[self.theme]


# ----------------------------------------------------------------------------
# 1. Breaking News Card (Fotoğraf + Opsiyonel Inset + 1-4 Alt İkonlu Kutu)
# ----------------------------------------------------------------------------


class InsetMedia(BaseModel):
    """Circular detail or person inset overlay on breaking news cards."""

    image_url: str
    caption_title: str | None = None
    caption_subtitle: str | None = None
    position: Literal["left", "right"] = "right"


class IconSummaryItem(BaseModel):
    """Bottom summary box with icon, bold lead, and short explanation."""

    icon: str = "alert"
    highlight_title: str
    body_text: str


class BreakingNewsCardPayload(BaseCardPayload):
    """Payload for `breaking_news.html` single-slide rich news card."""

    template_type: TemplateType = TemplateType.BREAKING_NEWS
    kicker: str = "SON DAKİKA"
    headline_white: str = Field(min_length=2)
    headline_accent: str = Field(min_length=2)
    subheadline: str | None = None
    background_image: str
    inset: InsetMedia | None = None
    summary_items: list[IconSummaryItem] = Field(default_factory=list, max_length=4)


# ----------------------------------------------------------------------------
# 2. Viral 2-Slide Carousel (Kapak Kancası + Siyah Detay Metni Slaytı)
# ----------------------------------------------------------------------------


class ViralCarouselPayload(BaseCardPayload):
    """Payload for `viral_carousel` (Slide 1 hook cover + Slide 2+ story text)."""

    template_type: TemplateType = TemplateType.VIRAL_CAROUSEL
    cover_image: str
    hook_headline: str = Field(min_length=3)
    hook_subheadline: str
    detail_lead: str = Field(min_length=5)
    detail_paragraphs: list[str] = Field(min_length=1)


# ----------------------------------------------------------------------------
# 3. Pharmacy on Duty Card (Nöbetçi Eczaneler — Dinamik 2 veya 3 Sütun Izgara)
# ----------------------------------------------------------------------------


class PharmacyItem(BaseModel):
    """Single pharmacy on duty entry."""

    name: str
    address: str
    phone: str


class PharmacyDutyPayload(BaseCardPayload):
    """Payload for `pharmacy_duty.html` daily on-duty pharmacy board."""

    template_type: TemplateType = TemplateType.PHARMACY_DUTY
    city_badge: str = "GAZİANTEP"
    district_title: str = "ŞAHİNBEY"
    slogan: str = "Sağlığınız Her Zaman Önceliğimiz"
    duty_start_label: str
    duty_end_label: str
    background_image: str | None = None
    pharmacies: list[PharmacyItem] = Field(min_length=1)

    @property
    def grid_columns(self) -> Literal[2, 3]:
        """Choose 2-col layout for <=6 or 8 items, 3-col layout for 7 or >=9 items."""
        count = len(self.pharmacies)
        if count == 7 or count >= 9:
            return 3
        return 2

    @property
    def show_filler_wish_card(self) -> bool:
        """Show 'Sağlıklı Günler Dileriz' filler card when 7 items leave a grid gap."""
        return len(self.pharmacies) == 7


# ----------------------------------------------------------------------------
# 4. Utility Outage Card (EDAŞ Elektrik & GASKİ Su Kesintileri + Çoklu Slayt)
# ----------------------------------------------------------------------------


class OutageBlockItem(BaseModel):
    """Single time-window outage block with affected streets/neighborhoods."""

    time_range: str
    district: str = "ŞAHİNBEY İLÇESİ"
    reason: str
    affected_streets: str


class UtilityOutagePayload(BaseCardPayload):
    """Payload for `power_outage.html` supporting automatic multi-slide pagination."""

    template_type: TemplateType = TemplateType.POWER_OUTAGE
    theme: VisualTheme = VisualTheme.AMBER_UTILITY
    utility_kind: Literal["ELEKTRİK", "SU"] = "ELEKTRİK"
    district_header: str = "ŞAHİNBEY'DE"
    date_label: str
    day_label: str
    source_name: str = "Toroslar EDAŞ"
    disclaimer: str = (
        "Kesinti saatlerinde teknik/idari nedenlerle değişiklik olabilir. "
        "Güncel bilgi için resmi kurumu kontrol ediniz."
    )
    background_image: str | None = None
    outages: list[OutageBlockItem] = Field(min_length=1)

    def paginate_outages(self, max_per_slide: int = 4) -> list[list[OutageBlockItem]]:
        """Split outage blocks into chunks so long street lists never overflow."""
        if max_per_slide < 1:
            msg = "max_per_slide must be >= 1"
            raise ValueError(msg)
        return [
            self.outages[idx : idx + max_per_slide]
            for idx in range(0, len(self.outages), max_per_slide)
        ]


# ----------------------------------------------------------------------------
# 5. Price / Tariff Comparison Card (Zam, İndirim, Öncesi-Sonrası Kartı)
# ----------------------------------------------------------------------------


class PriceTierComparison(BaseModel):
    """Single comparison box (e.g. TAM BİLET: 39,90 TL -> 45 TL)."""

    tier_title: str
    old_value: str
    new_value: str
    diff_badge: str


class ImpactSummaryItem(BaseModel):
    """Bottom daily/monthly impact callout."""

    icon: str = "user"
    description: str
    highlighted_value: str


class ComparisonCardPayload(BaseCardPayload):
    """Payload for `comparison_card.html` tariff/price change card."""

    template_type: TemplateType = TemplateType.COMPARISON_CARD
    kicker: str = "GAZİANTEP'TE"
    headline_white: str
    headline_accent: str
    background_image: str
    tiers: list[PriceTierComparison] = Field(min_length=1, max_length=4)
    impact_items: list[ImpactSummaryItem] = Field(default_factory=list, max_length=3)


# ----------------------------------------------------------------------------
# 6. Citizen Voice / Official Quote Card (Sizden Gelenler & Demeç Kartı)
# ----------------------------------------------------------------------------


class QuoteVoicePayload(BaseCardPayload):
    """Payload for `quote_voice.html` citizen report or official statement card."""

    template_type: TemplateType = TemplateType.QUOTE_VOICE
    badge_label: str = "SİZDEN GELENLER"
    quote_text: str = Field(min_length=5)
    speaker_name: str
    speaker_role: str | None = None
    background_image: str | None = None
    portrait_image: str | None = None
    call_to_action: str = "Mahallenizdeki sorunları DM üzerinden bize iletebilirsiniz."


# ----------------------------------------------------------------------------
# 7. Respectful Memorial / Condolence Card (Siyah-Beyaz Vefat & Taziye Kartı)
# ----------------------------------------------------------------------------


class MemorialCardPayload(BaseCardPayload):
    """Payload for `memorial_card.html` enforcing Noir/Silver respectful palette."""

    template_type: TemplateType = TemplateType.MEMORIAL_CARD
    theme: VisualTheme = VisualTheme.NOIR_MEMORIAL
    header_badge: str = "BAŞIMIZ SAĞ OLSUN"
    person_name: str = Field(min_length=2)
    person_subtitle: str | None = None
    portrait_image: str | None = None
    message_body: str = Field(min_length=5)
    funeral_info: str | None = None


# ----------------------------------------------------------------------------
# 8. Daily Morning Brief 9:16 Story (Hava Durumu + Döviz/Altın + Akaryakıt)
# ----------------------------------------------------------------------------


class WeatherDaySummary(BaseModel):
    """Single day entry in the 3-day morning weather forecast strip."""

    day_label: str
    icon_key: str = "partly_cloudy"
    condition_label: str
    temp_min: int
    temp_max: int
    rain_prob: int = 0


class MarketMetricItem(BaseModel):
    """Single live financial metric card (USD, EUR, Gram Altın, Çeyrek Altın)."""

    code: str
    label: str
    value_formatted: str
    change_pct: float | None = None

    @property
    def change_label(self) -> str | None:
        if self.change_pct is None:
            return None
        sign = "+" if self.change_pct > 0 else ""
        return f"{sign}{self.change_pct:.2f}%".replace(".", ",")

    @property
    def trend(self) -> Literal["up", "down", "flat"]:
        if self.change_pct is None or abs(self.change_pct) < 0.005:
            return "flat"
        return "up" if self.change_pct > 0 else "down"


class FuelPriceItem(BaseModel):
    """Single Şahinbey pump fuel price entry (Benzin, Motorin, LPG)."""

    label: str
    price_formatted: str
    unit: str = "₺/LT"


class MorningBriefPayload(BaseModel):
    """Payload for the 1080x1920 (9:16) automated daily Gaziantep morning Story card."""

    brand_name: str = "ŞAHİNBEY SON DAKİKA"
    instagram_handle: str = "@sahinbeysondakika"
    logo_path: str = "assets/logo.jpg"
    city: str = "GAZİANTEP"
    district: str = "ŞAHİNBEY"
    greeting: str = "GÜNAYDIN ŞAHİNBEY"
    date_label: str
    current_temp: int | None = None
    feels_like: int | None = None
    humidity: int | None = None
    wind_kmh: int | None = None
    current_condition: str = ""
    current_icon: str = "partly_cloudy"
    today_min: int | None = None
    today_max: int | None = None
    today_rain_prob: int | None = None
    forecast_days: list[WeatherDaySummary] = Field(default_factory=list)
    markets: list[MarketMetricItem] = Field(default_factory=list)
    fuels: list[FuelPriceItem] = Field(default_factory=list)
    background_image: str | None = None
    footer_note: str = "HAYIRLI SABAHLAR • GÜNCEL VERİLER"


# ----------------------------------------------------------------------------
# 9. Viral 10-Question Interactive Quiz Reel (1080x1920 30fps Motion Graphics)
# ----------------------------------------------------------------------------

_TR_UPPER_MAP = str.maketrans(
    {"i": "İ", "ı": "I", "ğ": "Ğ", "ü": "Ü", "ş": "Ş", "ö": "Ö", "ç": "Ç"}
)


class QuizQuestionItem(BaseModel):
    """Single quiz question + short unambiguous answer for 10-question Reels."""

    question: str = Field(min_length=8, max_length=125)
    answer: str = Field(min_length=1, max_length=42)

    @property
    def clue_letter(self) -> str:
        """Return Turkish-aware uppercase first alphanumeric letter of the answer."""
        for ch in self.answer.strip():
            if ch.isalnum():
                return ch.translate(_TR_UPPER_MAP).upper()
        return "?"


class QuizReelScript(BaseModel):
    """Complete 10-question Gaziantep/Şahinbey viral Quiz Reel script & branding."""

    topic_key: str = "sahinbey"
    header_title: str = Field(default="ŞAHİNBEY SORU-CEVAP", max_length=38)
    hook_line_muted: str = Field(default="Şahinbey'i ne kadar", max_length=42)
    hook_line_accent: str = Field(default="tanıyorsun?", max_length=28)
    outro_headline: str = Field(default="Sen kaçını bildin?", max_length=40)
    outro_cta: str = Field(
        default="Skorunu yoruma yaz, arkadaşını etiketle!",
        max_length=72,
    )
    questions: list[QuizQuestionItem] = Field(min_length=10, max_length=10)
    caption: str = Field(min_length=10)
    brand_name: str = "ŞAHİNBEY SON DAKİKA"
    instagram_handle: str = "@sahinbeysondakika"
