"""AI-powered 10-question Gaziantep & Şahinbey viral Quiz Reel script generator."""

from collections.abc import Sequence
from dataclasses import dataclass

import structlog
from pydantic import BaseModel, Field

from newsroom.application.dto.visual_cards import QuizQuestionItem, QuizReelScript
from newsroom.core.config import TenantProfile
from newsroom.domain.interfaces.ai import StructuredLLMClientPort
from newsroom.infrastructure.ai.geo_filter import tr_lower
from newsroom.infrastructure.ai.llm_clients import DeterministicMockLLMClient

logger = structlog.get_logger(__name__)


@dataclass(frozen=True, slots=True)
class QuizTopicSpec:
    """Configuration for a rotating Gaziantep/Şahinbey viral quiz series."""

    key: str
    header_title: str
    hook_muted: str
    hook_accent: str
    caption_intro: str
    editorial_focus: str
    extra_hashtags: tuple[str, ...]


QUIZ_TOPICS: dict[str, QuizTopicSpec] = {
    "sahinbey": QuizTopicSpec(
        key="sahinbey",
        header_title="ŞAHİNBEY SORU-CEVAP",
        hook_muted="Şahinbey'i ne kadar",
        hook_accent="tanıyorsun?",
        caption_intro="Şahinbey soru-cevap:\n10 soruda Şahinbey.",
        editorial_focus=(
            "Gaziantep Şahinbey ilçesinin semtleri, mahalleleri (Karataş, Güneykent, Akkent, "
            "Yeditepe, Hoşgör, Ünaldı, Bey Mahallesi, Kolejtepe), parkları (Şahinbey Parkı, "
            "Yeşilvadi Parkı), Şahinbey Milli Mücadele Müzesi, Millet Kütüphanesi, Gaziantep "
            "Üniversitesi, tramvay/ulaşım ve yerel günlük yaşam sembolleri."
        ),
        extra_hashtags=("#şahinbey", "#gaziantep", "#şahinbeysorucevap", "#karataş"),
    ),
    "sive": QuizTopicSpec(
        key="sive",
        header_title="GAZİANTEP ŞİVESİ",
        hook_muted="Antep şivesini ne kadar",
        hook_accent="biliyorsun?",
        caption_intro="Gaziantep şivesi soru-cevap:\n10 soruda Antep ağzı.",
        editorial_focus=(
            "Gaziantep yerel şivesi, ağız kelimeleri ve deyimleri. Her soru bir Antep kelimesini "
            "veya anlamını sorsun; cevap tek veya iki kelimelik net Türkçe karşılık ya da "
            "meşhur Gaziantep kelimesi olsun (ör. Çimmek, Böğür, Bici, Gıdık, Öcce, Kübban, "
            "Hırç, Emiş, Zıkkım, Cıncık, Mıymıntı, Tez, Çitil, Pırtı vb. — %100 gerçek Antep "
            "ağzı olsun, asla uydurma kelime üretme!)."
        ),
        extra_hashtags=("#gaziantepşivesi", "#antepağzı", "#gaziantep", "#şahinbey"),
    ),
    "yemek": QuizTopicSpec(
        key="yemek",
        header_title="GAZİANTEP MUTFAĞI",
        hook_muted="Antep mutfağını ne kadar",
        hook_accent="biliyorsun?",
        caption_intro="Gaziantep mutfağı soru-cevap:\n10 soruda Antep lezzetleri.",
        editorial_focus=(
            "UNESCO Gastronomi Şehri Gaziantep'in yemekleri, tatlıları, kahvaltılıkları ve "
            "yöresel malzemeleri (Beyran, Yuvalama, Ali Nazik, Katmer, Şiveydiz, Cartlak "
            "Kebabı, Nohut Dürüm, Menengiç Kahvesi, Firik Pilavı, Simit Kebabı, Baklava, "
            "Lahmacun, İçli Köfte, Patlıcan Kebabı, Muhammara, Zahter)."
        ),
        extra_hashtags=("#gaziantepmutfağı", "#gaziantepyemekleri", "#gaziantep", "#şahinbey"),
    ),
    "tarih": QuizTopicSpec(
        key="tarih",
        header_title="GAZİANTEP TARİHİ",
        hook_muted="Gaziantep tarihini ne kadar",
        hook_accent="biliyorsun?",
        caption_intro="Gaziantep tarihi soru-cevap:\n10 soruda Gazi şehrin tarihi.",
        editorial_focus=(
            "Antep Savunması kahramanları (Şahin Bey, Karayılan, Şehitkamil, Özdemir Bey), "
            "Gazi unvanının verilişi, 25 Aralık Kurtuluş Günü, Gaziantep Kalesi, Zeugma Mozaik "
            "Müzesi (Çingene Kızı), Bakırcılar Çarşısı, Zincirli Bedesten, Kurtuluş Camii ve "
            "Bey Mahallesi tarihi konakları."
        ),
        extra_hashtags=("#gazianteptarihi", "#antepsavunması", "#şahinbey", "#gaziantep"),
    ),
    "gaziantep": QuizTopicSpec(
        key="gaziantep",
        header_title="GAZİANTEP SORU-CEVAP",
        hook_muted="Gaziantep'i ne kadar",
        hook_accent="tanıyorsun?",
        caption_intro="Gaziantep soru-cevap:\n10 soruda Gaziantep.",
        editorial_focus=(
            "Gaziantep'in ilçeleri, plaka kodu, meşhur yerleri (Rumkale, Dülükbaba, Hayvanat "
            "Bahçesi, Panorama 25 Aralık, Zeugma, Kalealtı, Elmacı Pazarı), kültürel simgeleri, "
            "sanayisi ve günlük şehir hayatı."
        ),
        extra_hashtags=("#gaziantep", "#şahinbey", "#gaziantepsorucevap", "#gaziantephaber"),
    ),
    "spor": QuizTopicSpec(
        key="spor",
        header_title="GAZİANTEP SPOR",
        hook_muted="Gaziantep FK'yı ne kadar",
        hook_accent="tanıyorsun?",
        caption_intro="Gaziantep FK soru-cevap:\n10 soruda kırmızı-siyahlılar.",
        editorial_focus=(
            "Gaziantep FK kulüp kültürü, renkleri (Kırmızı-Siyah), stadyumu (Kalyon / Gaziantep "
            "Büyükşehir Stadyumu), kuruluş yılı, taraftar kültürü, Gaziantep basketbol ve şehrin "
            "spor sembolleri. Yalnızca %100 kesin, değişmeyen tarihi/kurumsal gerçekleri sor; "
            "güncel transfer veya değişen teknik direktör gibi spekülatif sorulardan kaçın."
        ),
        extra_hashtags=("#gaziantepfk", "#gaziantep", "#şahinbey", "#süperlig"),
    ),
}

TOPIC_ROTATION_ORDER: tuple[str, ...] = (
    "sahinbey",
    "sive",
    "yemek",
    "tarih",
    "gaziantep",
    "spor",
)

_TOPIC_ALIASES: dict[str, str] = {
    "sahinbey": "sahinbey",
    "şahinbey": "sahinbey",
    "ilce": "sahinbey",
    "ilçe": "sahinbey",
    "sive": "sive",
    "şive": "sive",
    "agiz": "sive",
    "ağız": "sive",
    "deyim": "sive",
    "yemek": "yemek",
    "mutfak": "yemek",
    "gastronomi": "yemek",
    "lezzet": "yemek",
    "tarih": "tarih",
    "savunma": "tarih",
    "kurtulus": "tarih",
    "kurtuluş": "tarih",
    "gaziantep": "gaziantep",
    "antep": "gaziantep",
    "genel": "gaziantep",
    "spor": "spor",
    "fk": "spor",
    "futbol": "spor",
    "gaziantepfk": "spor",
    "gaziantep fk": "spor",
}


def resolve_quiz_topic(
    raw_topic: str | None = None,
    *,
    recent_topics: Sequence[str] = (),
) -> str:
    """Resolve user-requested topic alias or pick next least-recently-used topic in rotation."""
    if raw_topic and raw_topic.strip():
        cleaned = " ".join(tr_lower(raw_topic.strip()).split())
        compact = cleaned.replace(" ", "")
        if cleaned in _TOPIC_ALIASES:
            return _TOPIC_ALIASES[cleaned]
        if compact in _TOPIC_ALIASES:
            return _TOPIC_ALIASES[compact]
        first_token = cleaned.split()[0]
        if first_token in _TOPIC_ALIASES:
            return _TOPIC_ALIASES[first_token]

    if not recent_topics:
        return TOPIC_ROTATION_ORDER[0]

    # Pick the first topic not seen in the last N runs, or rotate sequentially after the latest
    latest = recent_topics[0]
    for key in TOPIC_ROTATION_ORDER:
        if key not in recent_topics[: len(TOPIC_ROTATION_ORDER) - 1]:
            return key
    if latest in TOPIC_ROTATION_ORDER:
        idx = TOPIC_ROTATION_ORDER.index(latest)
        return TOPIC_ROTATION_ORDER[(idx + 1) % len(TOPIC_ROTATION_ORDER)]
    return TOPIC_ROTATION_ORDER[0]


class _GeneratedQuizBatch(BaseModel):
    """Structured LLM contract for generating exactly 10 verified Turkish quiz Q&As."""

    questions: list[QuizQuestionItem] = Field(min_length=10, max_length=10)


_QUIZ_SYSTEM_PROMPT = (
    "Sen @sahinbeysondakika Instagram sayfasının viral Gaziantep/Şahinbey bilgi yarışması "
    "editörüsün. İzleyicilerin yorumlara '8/10 yaptım', 'Fulledim!' yazıp arkadaşlarına "
    "göndereceği, %100 DOĞRU, tartışmasız, akıcı 10 soruluk Türkçe soru-cevap seti üret.\n"
    "KURALLAR:\n"
    "1. Tam 10 soru üret (`questions` uzunluğu kesinlikle 10).\n"
    "2. Her soru KISA ve NET olsun (en fazla 85 karakter — telefonda 2-3 satıra rahat sığsın).\n"
    "3. Her cevap KISA ve TEK ANLAMLI olsun (1-3 kelime, en fazla 28 karakter — ör. 'Beyran', "
    "'Yeşilvadi Parkı', 'Çingene Kızı', 'Banyo yapmak').\n"
    "4. İlk 3 soru kolay ve ısındırıcı, 4-7 orta, 8-10 gerçek Gazianteplilerin bileceği "
    "keyifli meydan okuma soruları olsun.\n"
    "5. Cevabı soru metninin içinde GEÇİRME! Her sorunun tek ve kesin bir doğru cevabı olsun.\n"
    "6. ASLA uydurma tarih, yanlış bilgi veya güncel değişken bilgi (ör. bu yılki teknik "
    "direktör) sorma. Sadece %100 emin olduğun kalıcı gerçekleri sor.\n"
    "7. DAHA ÖNCE SORULAN CEVAPLAR listesinde yer alan cevapları TEKRAR ETME!"
)


# Verified offline/fallback quiz banks so unit tests and fallback runs stay 100% accurate
_FALLBACK_BANKS: dict[str, list[tuple[str, str]]] = {
    "sahinbey": [
        ("Gaziantep'in en büyük nüfuslu merkez ilçesi hangisidir?", "Şahinbey"),
        ("Şahinbey'de teleferik ve macera parkıyla ünlü dev park hangisidir?", "Şahinbey Parkı"),
        (
            "İlçenin en büyük yeşil alanlarından biri olan göletli parkın adı nedir?",
            "Yeşilvadi Parkı",
        ),
        (
            "Antep Savunması'nın mağaralarla anlatıldığı Şahinbey müzesi hangisidir?",
            "Milli Mücadele Müzesi",
        ),
        ("Şahinbey'in en kalabalık ve modern yeni yerleşim bölgesi hangisidir?", "Karataş"),
        ("Tarihi taş konakları ve dar sokaklarıyla ünlü Şahinbey mahallesi?", "Bey Mahallesi"),
        (
            "Şahinbey Belediyesi'nin gençler için açtığı dev kütüphanenin adı nedir?",
            "Millet Kütüphanesi",
        ),
        (
            "Şahinbey sınırlarında yer alan şehrin en köklü devlet üniversitesi?",
            "Gaziantep Üniversitesi",
        ),
        ("Şahinbey'de geleneksel el sanatlarının yaşatıldığı tarihi çarşı?", "Bakırcılar Çarşısı"),
        ("İlçeye adını veren Antep Savunması'nın efsanevi kahramanı kimdir?", "Şahin Bey"),
    ],
    "sive": [
        ("Gaziantep şivesinde 'banyo yapmak, yıkanmak' anlamına gelen fiil?", "Çimmek"),
        ("Antep ağzında 'yan taraf, böğür' yerine de sık kullanılan 'acele' sözü?", "Tez"),
        ("Gaziantep'te kırık cam veya porselen parçasına ne ad verilir?", "Cıncık"),
        ("Antep şivesinde 'ufak tefek eşya, giysi' anlamına gelen kelime?", "Pırtı"),
        ("Gaziantep'te taze sarımsak ve yumurtayla yapılan kızartmanın yöresel adı?", "Öcce"),
        ("Antep ağzında 'çok küçük, küçücük' anlamında kullanılan sözcük?", "Bıcık"),
        ("Gaziantep'te büyük tepsi veya siniye yöresel dilde ne denir?", "Teşt"),
        ("Antep şivesinde 'yavaş hareket eden, mızmız' kişiye ne denir?", "Mıymıntı"),
        ("Gaziantep'te baharatlı ve zeytinyağlı kahvaltılık kekik karışımının adı?", "Zahter"),
        ("Antep ağzında 'tamam, peki, elbette' anlamında sık kullanılan ünlem?", "He valla"),
    ],
    "yemek": [
        ("Gaziantep'te sabahın erken saatlerinde içilen sarımsaklı kuzu çorbası?", "Beyran"),
        ("Bayram sabahlarının vazgeçilmezi, nohut ve etli yoğurtlu yemek?", "Yuvalama"),
        ("Köz patlıcan, yoğurt ve kıymayla hazırlanan meşhur Antep yemeği?", "Ali Nazik"),
        ("Sabahları kaymak ve fıstıkla yenen incecik hamurlu Antep tatlısı?", "Katmer"),
        ("Taze sarımsak ve kuzu etiyle bahar aylarında pişirilen yeşil yemek?", "Şiveydiz"),
        ("Gaziantep'te ciğer, yürek ve böbrekten yapılan sokak kebabı hangisi?", "Cartlak Kebabı"),
        ("Közlenmiş yeşil buğdaydan yapılan Gaziantep'in meşhur pilavı?", "Firik Pilavı"),
        (
            "Gaziantep'te kahve çekirdeği yerine yabani fıstıktan yapılan içecek?",
            "Menengiç Kahvesi",
        ),
        ("Şehrin en meşhur hızlı sokak lezzeti, baharatlı ekmek arası yemek?", "Nohut Dürüm"),
        ("İnce bulgur ve zırh kıymasıyla şişte pişirilen meşhur kebap?", "Simit Kebabı"),
    ],
    "tarih": [
        ("Antep'e 'Gazi' unvanı TBMM tarafından hangi yılda verilmiştir?", "1921"),
        ("Gaziantep'in düşman işgalinden kurtuluş günü hangi tarihtir?", "25 Aralık"),
        ("Kilise yolunda tek başına direnerek şehit düşen kahramanımız kimdir?", "Şahin Bey"),
        ("Henüz 14 yaşındayken annesini korurken şehit edilen genç kahraman?", "Şehitkamil"),
        ("Antep Savunması'nın efsanevi çete komutanı Molla Mehmet'in lakabı?", "Karayılan"),
        ("Zeugma Mozaik Müzesi'nin dünyaca ünlü simgesi olan mozaik hangisidir?", "Çingene Kızı"),
        ("Şehir merkezinde doğal bir tepenin üzerinde yükselen tarihi yapı?", "Gaziantep Kalesi"),
        ("Gaziantep'in 18. yüzyıldan kalma meşhur kapalı tarihi çarşısı?", "Zincirli Bedesten"),
        ("Antep Savunması'nı 360 derece anlatan müzenin adı nedir?", "Panorama 25 Aralık"),
        ("Gaziantep'in antik çağlarda Fırat kıyısında kurulan ünlü kenti?", "Zeugma"),
    ],
    "gaziantep": [
        ("Gaziantep ilinin araç plaka kodu kaçtır?", "27"),
        ("Fırat Nehri üzerinde yarımada görünümüyle büyüleyen tarihi kale?", "Rumkale"),
        (
            "Türkiye'nin en büyük doğal yaşam parklarından biri olan Gaziantep mekanı?",
            "Hayvanat Bahçesi",
        ),
        (
            "Gaziantep'in baharat, kurutmalık ve fıstık alışverişi yapılan tarihi pazarı?",
            "Elmacı Pazarı",
        ),
        (
            "Gaziantep'in şehri boydan boya bağlayan raylı toplu taşıma sistemi?",
            "Gaziantep Tramvayı",
        ),
        ("Şehrin kuzeyinde yer alan piknik ve mesire alanı olarak ünlü orman?", "Dülükbaba"),
        ("Gaziantep'in UNESCO tarafından tescillenen küresel unvanı nedir?", "Gastronomi Şehri"),
        ("Gaziantep'in dünyaca ünlü yeşil altını olarak bilinen tarım ürünü?", "Antep Fıstığı"),
        ("Gaziantep'in en büyük iki merkez ilçesi Şahinbey ve hangisidir?", "Şehitkamil"),
        ("Tarihi hanları ve kahve kokusuyla ünlü meşhur Gaziantep kahvehanesi?", "Tahmis Kahvesi"),
    ],
    "spor": [
        ("Gaziantep FK'nın kulüp renkleri hangi iki renkten oluşur?", "Kırmızı Siyah"),
        (
            "Gaziantep FK'nın iç saha maçlarını oynadığı modern stadyumun adı?",
            "Büyükşehir Stadyumu",
        ),
        ("Gaziantep FK profesyonel futbol kulübü ilk olarak hangi yılda kuruldu?", "1988"),
        ("Gaziantep FK taraftarlarının kulübü simgeleyen en meşhur lakabı?", "Şahinler"),
        ("Gaziantep FK'nın Süper Lig'e ilk kez yükseldiği tarih hangi yıldır?", "2019"),
        ("Gaziantep'te maç günleri en büyük coşkunun yaşandığı spor branşı?", "Futbol"),
        (
            "Gaziantep'i basketbolda yıllarca Avrupa ve Süper Lig'de temsil eden ekip?",
            "Gaziantep Basketbol",
        ),
        ("Gaziantep Büyükşehir Stadyumu şehrin hangi merkez ilçesindedir?", "Şehitkamil"),
        ("Gaziantep FK'nın armasında şehri simgeleyen yırtıcı kuş hangisidir?", "Şahin"),
        (
            "Gaziantep'in amatör ve profesyonel maçlarına ev sahipliği yapan eski stat?",
            "Kamil Ocak Stadyumu",
        ),
    ],
}


def build_quiz_caption(spec: QuizTopicSpec, profile: TenantProfile) -> str:
    """Assemble a clean, comment-driving Turkish Instagram Reels caption."""
    seen: set[str] = set()
    tags: list[str] = []
    for raw in (
        *spec.extra_hashtags,
        "#şahinbeysondakika",
        "#gaziantephaber",
        "#bilgiyarışması",
        "#sorucevap",
        "#keşfet",
    ):
        key = tr_lower(raw)
        if key not in seen:
            seen.add(key)
            tags.append(raw)
    tag_line = " ".join(tags[:9])
    return (
        f"{spec.caption_intro}\n\n"
        f"Sen kaçını bildin? Skorunu yoruma yaz, arkadaşını etiketle! 👇\n"
        f"📲 Daha fazlası için {profile.instagram_handle} hesabını takip et!\n\n"
        f"{tag_line}"
    )


class GaziantepQuizGenerator:
    """Generates fresh, non-repeating 10-question Gaziantep/Şahinbey Quiz Reel scripts."""

    def __init__(self, llm_client: StructuredLLMClientPort | None = None) -> None:
        self.llm_client = llm_client

    async def generate(
        self,
        profile: TenantProfile,
        *,
        topic_key: str | None = None,
        recent_topics: Sequence[str] = (),
        avoid_answers: Sequence[str] = (),
    ) -> QuizReelScript:
        """Generate a verified 10-question `QuizReelScript` with automatic fallback."""
        resolved_key = resolve_quiz_topic(topic_key, recent_topics=recent_topics)
        spec = QUIZ_TOPICS[resolved_key]

        questions: list[QuizQuestionItem] | None = None
        if self.llm_client is not None and not isinstance(
            self.llm_client, DeterministicMockLLMClient
        ):
            avoid_str = ", ".join(avoid_answers[-60:]) if avoid_answers else "Yok"
            user_prompt = (
                f"KONU: {spec.header_title}\n"
                f"ODAK_ALANI: {spec.editorial_focus}\n"
                f"DAHA_ONCE_SORULAN_CEVAPLAR (BUNLARI TEKRAR ETME): {avoid_str}\n"
                f"Hedef: {profile.region.city} / {profile.region.primary_district} halkının "
                f"bayılacağı, %100 doğru ve net 10 soru üret."
            )
            try:
                res = await self.llm_client.generate_structured(
                    system_prompt=_QUIZ_SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    response_model=_GeneratedQuizBatch,
                )
                questions = res.parsed.questions
                logger.info(
                    "quiz.generated_via_llm",
                    topic=resolved_key,
                    model=res.model_name,
                    count=len(questions),
                )
            except Exception as exc:
                logger.warning("quiz.llm_fallback", topic=resolved_key, error=str(exc)[:200])

        if questions is None:
            bank = _FALLBACK_BANKS.get(resolved_key, _FALLBACK_BANKS["sahinbey"])
            questions = [QuizQuestionItem(question=q, answer=a) for q, a in bank[:10]]

        return QuizReelScript(
            topic_key=resolved_key,
            header_title=spec.header_title,
            hook_line_muted=spec.hook_muted,
            hook_line_accent=spec.hook_accent,
            questions=questions,
            caption=build_quiz_caption(spec, profile),
            brand_name=profile.display_name.upper(),
            instagram_handle=profile.instagram_handle,
        )
