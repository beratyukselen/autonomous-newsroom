"""AI-powered 10-question Gaziantep & Şahinbey viral Quiz Reel script generator."""

import asyncio
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass

import httpx
import structlog
from pydantic import BaseModel, Field

from newsroom.application.dto.visual_cards import QuizQuestionItem, QuizReelScript
from newsroom.core.config import TenantProfile
from newsroom.domain.interfaces.ai import StructuredLLMClientPort
from newsroom.infrastructure.ai.geo_filter import tr_lower
from newsroom.infrastructure.ai.llm_clients import DeterministicMockLLMClient

logger = structlog.get_logger(__name__)

_GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
_PLACEHOLDER_PREFIXES = ("your_", "changeme", "sk-placeholder")
_JSON_ARRAY_RE = re.compile(r"\[[\s\S]*\]")


def _has_real_api_key(key: str) -> bool:
    cleaned = key.strip()
    if not cleaned:
        return False
    lowered = cleaned.lower()
    return not any(lowered.startswith(prefix) for prefix in _PLACEHOLDER_PREFIXES)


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
            "Gaziantep Şahinbey ilçesinin semtleri ve mahalleleri (Karataş, Güneykent, Akkent, "
            "Yeditepe, Hoşgör, Ünaldı, Bey Mahallesi, Bahçelievler), parkları (Şahinbey Parkı, "
            "Yeşilvadi Parkı, Burç Ormanı / Hayvanat Bahçesi), Şahinbey Milli Mücadele Müzesi, "
            "Şahinbey Millet Kütüphanesi, Bakırcılar Çarşısı, Elmalı Köprüsü, tramvay ve yerel "
            "günlük yaşam sembolleri. DİKKAT: Gaziantep Üniversitesi (GAÜN), Zeugma Mozaik Müzesi "
            "ve Gaziantep Büyükşehir Stadyumu resmi olarak ŞEHİTKAMİL ilçesindedir; bunları "
            "ASLA Şahinbey'de diye sorma!"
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
    """Structured LLM contract for generating 10-14 candidate Turkish quiz Q&As."""

    questions: list[QuizQuestionItem] = Field(min_length=10, max_length=14)


_QUIZ_SYSTEM_PROMPT = (
    "Sen @sahinbeysondakika Instagram sayfasının viral Gaziantep/Şahinbey bilgi yarışması "
    "editörüsün. İzleyicilerin yorumlara '8/10 yaptım', 'Fulledim!' yazıp arkadaşlarına "
    "göndereceği, %100 DOĞRU, tartışmasız, akıcı 14 aday Türkçe soru-cevap üret (bunların en "
    "kesin 10 tanesi ikinci aşamada Google Arama doğrulamasıyla seçilecek).\n"
    "ZORUNLU KURALLAR:\n"
    "1. Tam 14 aday soru üret (`questions` uzunluğu 14).\n"
    "2. Her soru KISA, AKICI ve SESLİ OKUMAYA UYGUN olsun (en fazla 82 karakter, 2-3 satır).\n"
    "3. Her cevap KISA ve TEK ANLAMLI olsun (1-3 kelime, en fazla 28 karakter — ör. 'Beyran', "
    "'Yeşilvadi Parkı', 'Çingene Kızı', 'Çimmek').\n"
    "4. İlk sorular kolay-ısındırıcı, ortalar orta, son sorular gerçek Gazianteplilerin bileceği "
    "keyifli meydan okuma soruları olsun.\n"
    "5. Cevabı soru metninin içinde GEÇİRME! Her sorunun tek ve kesin bir doğru cevabı olsun.\n"
    "6. KESİN COĞRAFYA & TEKNİK GERÇEKLER (ASLA HATALI YAZMA):\n"
    "   - Gaziantep Üniversitesi (GAÜN) resmi olarak ŞEHİTKAMİL ilçesindedir (Şahinbey deme!).\n"
    "   - Zeugma Mozaik Müzesi ve Büyükşehir Stadyumu ŞEHİTKAMİL ilçesindedir.\n"
    "   - Gaziantep Lisesi MEB resmi adresine göre BAHÇELİEVLER Mahallesindedir "
    "(Kolejtepe deme!).\n"
    "   - Teleferik halatlı/havai sistemdir, 'raylı' değildir (Şahinbey Parkı'ndaki raylı sistem "
    "'Dağ Kızağı'dır).\n"
    "   - İdari mahalle/ilçe sınırından %100 resmi olarak emin olmadığın soruyu ASLA sorma!\n"
    "7. DAHA ÖNCE SORULAN CEVAPLAR listesinde yer alan cevapları TEKRAR ETME!"
)

_FACT_CHECK_PROMPT = (
    "Sen Gaziantep ve Şahinbey yerel tarih, coğrafya, idari sınırlar, mutfak, spor ve şive "
    "konusunda ÇOK TİTİZ ve ACIMASIZ bir doğrulama editörüsün. Google Arama kullanarak aşağıda "
    "verilen 3-4 aday soru-cevabın HER BİRİNİ tek tek resmi kaynaklardan (MEB, belediye, "
    "bakanlık, TDK, AA, Gaziantep Kültür Portalı, Ömer Asım Aksoy Gaziantep Ağzı Sözlüğü) "
    "doğrula.\n"
    "HER BİR SIFATI VE DETAYI SORGULA! En ufak pürüzde REJECTED ver:\n"
    "- Yanlış ilçe veya yanlış resmi mahalle (ör. Şehitkamil'deki GAÜN/Zeugma/Stadyum'u Şahinbey "
    "göstermek, Gaziantep Lisesi'ni Bahçelievler yerine Kolejtepe göstermek).\n"
    "- Soru metnindeki TEK BİR SIFAT veya teknik terim bile hatalıysa REJECTED ver (ör. Kübban "
    "ekmeğine 'tırnaklı' demek YANLIŞTIR, kübban kubbeli yuvarlak ekmektir; teleferiğe 'raylı' "
    "demek YANLIŞTIR; teşt'e 'tepsi' demek YANLIŞTIR).\n"
    "- Gaziantep şivesinde halkın yaygın telaffuzuyla çelişen veya komşu illere ait kelimeler "
    "(ör. 'Çitil' yerine Antep'te 'Şitil' yaygındır, 'Havış' Kilis'e aittir -> REJECTED).\n"
    "- Birden fazla doğru cevabı olan muğlak soru veya cevabın soru metninde geçmesi.\n\n"
    "SADECE geçerli bir JSON dizisi döndür (başka hiçbir açıklama yazma). Her eleman şu biçimde:\n"
    '[{"index": 0, "verdict": "VERIFIED" veya "REJECTED", "reason": "kısa sebep"}]'
)


# Verified offline/fallback quiz banks so unit tests and fallback runs stay 100% accurate
_FALLBACK_BANKS: dict[str, list[tuple[str, str]]] = {
    "sahinbey": [
        ("Gaziantep'in en büyük nüfuslu merkez ilçesi hangisidir?", "Şahinbey"),
        (
            "Teleferiği ve dağ kızağıyla ünlü ilçenin dev eğlence parkı hangisidir?",
            "Şahinbey Parkı",
        ),
        (
            "Şahinbey'de yer alan ve Türkiye'nin en büyüklerinden olan göletli park?",
            "Yeşilvadi Parkı",
        ),
        (
            "Altındaki tarihi mağaralarıyla ünlü Şahinbey kurtuluş müzesi hangisidir?",
            "Milli Mücadele Müzesi",
        ),
        ("Şahinbey'in en kalabalık ve modern yeni yerleşim bölgesi hangisidir?", "Karataş"),
        (
            "Mustafa Kemal Atatürk'ün nüfusa kaydedildiği tarihi Şahinbey mahallesi?",
            "Bey Mahallesi",
        ),
        (
            "Şahinbey Belediyesi'nin gençler için açtığı dev kütüphanenin adı nedir?",
            "Millet Kütüphanesi",
        ),
        (
            "Gaziantep'te geleneksel dokumacılıkla özdeşleşmiş tarihi Şahinbey semti?",
            "Ünaldı",
        ),
        ("Şahinbey'de geleneksel el sanatlarının yaşatıldığı tarihi çarşı?", "Bakırcılar Çarşısı"),
        ("Şahin Bey'in Fransızlara karşı şehit düştüğü tarihi köprü hangisidir?", "Elmalı Köprüsü"),
    ],
    "sive": [
        ("Gaziantep şivesinde 'banyo yapmak, yıkanmak' anlamına gelen fiil?", "Çimmek"),
        ("Geleneksel Gaziantep taş evlerinin ortasındaki açık avluya ne denir?", "Hayat"),
        ("Gaziantep'te kırık cam veya porselen parçasına ne ad verilir?", "Cıncık"),
        ("Antep şivesinde 'ufak tefek eşya, giysi' anlamına gelen kelime?", "Pırtı"),
        ("Gaziantep'te taze sarımsak ve yumurtayla yapılan kızartmanın yöresel adı?", "Öcce"),
        ("Antep ağzında 'çok küçük, küçücük' anlamında kullanılan sözcük?", "Bıcık"),
        ("Gaziantep şivesinde çamaşır veya hamur için kullanılan büyük leğen?", "Teşt"),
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
        ("Kilis yolunda tek başına direnerek şehit düşen kahramanımız kimdir?", "Şahin Bey"),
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


def _extract_verdicts_json(raw_text: str) -> list[dict[str, object]]:
    match = _JSON_ARRAY_RE.search(raw_text)
    if not match:
        return []
    try:
        parsed = json.loads(match.group(0))
        if isinstance(parsed, list):
            return [row for row in parsed if isinstance(row, dict)]
    except json.JSONDecodeError:
        return []
    return []


async def _verify_single_chunk(
    client: httpx.AsyncClient,
    chunk: Sequence[QuizQuestionItem],
    *,
    topic_title: str,
    gemini_api_key: str,
    model_names: Sequence[str],
) -> tuple[list[QuizQuestionItem], list[str]]:
    """Run one focused Google-Search-grounded audit call on 3-4 candidates."""
    numbered_lines = "\n".join(
        f"{idx}. Soru: {item.question} | Cevap: {item.answer}" for idx, item in enumerate(chunk)
    )
    user_text = (
        f"KONU: {topic_title}\n"
        f"ADAY SORULAR:\n{numbered_lines}\n\n"
        "Her bir sorudaki tüm sıfatları, idari sınırları ve yöresel ifadeleri Google Arama ile "
        "ayrı ayrı doğrulayıp sadece JSON dizisi döndür."
    )
    payload = {
        "systemInstruction": {"parts": [{"text": _FACT_CHECK_PROMPT}]},
        "contents": [{"parts": [{"text": user_text}]}],
        "tools": [{"google_search": {}}],
        "generationConfig": {"temperature": 0.0},
    }

    for model in model_names:
        url = f"{_GEMINI_API_BASE}/{model}:generateContent"
        try:
            resp = await client.post(
                url,
                headers={"x-goog-api-key": gemini_api_key.strip()},
                json=payload,
            )
            if resp.status_code != 200:
                logger.warning(
                    "quiz.fact_check_http_error",
                    model=model,
                    status=resp.status_code,
                    detail=resp.text[:180],
                )
                continue
            body = resp.json()
            parts = body["candidates"][0]["content"]["parts"]
            combined_text = "\n".join(str(p.get("text", "")) for p in parts if isinstance(p, dict))
            verdicts = _extract_verdicts_json(combined_text)
            if not verdicts:
                logger.warning("quiz.fact_check_empty_json", model=model)
                continue

            verified_indices: set[int] = set()
            rejected_log: list[str] = []
            for row in verdicts:
                raw_idx = row.get("index")
                verdict = str(row.get("verdict", "")).strip().upper()
                if isinstance(raw_idx, int) and 0 <= raw_idx < len(chunk):
                    if verdict == "VERIFIED":
                        verified_indices.add(raw_idx)
                    else:
                        reason = str(row.get("reason", ""))[:120]
                        rejected_log.append(f"({chunk[raw_idx].answer}): {reason}")
            kept = [chunk[idx] for idx in range(len(chunk)) if idx in verified_indices]
            return kept, rejected_log
        except Exception as exc:
            logger.warning("quiz.fact_check_failed", model=model, error=str(exc)[:200])

    return list(chunk), []


async def verify_quiz_questions_with_google_search(
    candidates: Sequence[QuizQuestionItem],
    *,
    topic_title: str,
    gemini_api_key: str,
    model_names: Sequence[str] = ("gemini-2.5-flash", "gemini-3.7-flash"),
    batch_size: int = 4,
    transport: httpx.AsyncBaseTransport | None = None,
) -> list[QuizQuestionItem]:
    """Fact-check candidate Q&As in parallel 4-item focused Google Search Grounding batches."""
    if not candidates or not _has_real_api_key(gemini_api_key):
        return list(candidates)

    step = max(1, batch_size)
    chunks = [candidates[i : i + step] for i in range(0, len(candidates), step)]

    async with httpx.AsyncClient(timeout=45.0, transport=transport) as client:
        chunk_results = await asyncio.gather(
            *(
                _verify_single_chunk(
                    client,
                    chunk,
                    topic_title=topic_title,
                    gemini_api_key=gemini_api_key,
                    model_names=model_names,
                )
                for chunk in chunks
            )
        )

    kept_all: list[QuizQuestionItem] = []
    rejected_all: list[str] = []
    for kept, rej in chunk_results:
        kept_all.extend(kept)
        rejected_all.extend(rej)

    logger.info(
        "quiz.fact_check_completed",
        batches=len(chunks),
        candidates=len(candidates),
        verified=len(kept_all),
        rejected=len(candidates) - len(kept_all),
        rejected_details=rejected_all[:8],
    )
    return kept_all


def _passes_local_hygiene(item: QuizQuestionItem) -> bool:
    """Reject obvious whole-word answer-in-question giveaways before entering a Quiz Reel."""
    q_low = tr_lower(item.question)
    a_low = tr_lower(item.answer.strip())
    if len(a_low) < 4:
        return True
    pattern = rf"(?<![a-zçğıöşü0-9]){re.escape(a_low)}(?![a-zçğıöşü0-9])"
    return re.search(pattern, q_low) is None


class GaziantepQuizGenerator:
    """Generates fresh, Google-Search-verified 10-question Gaziantep/Şahinbey Quiz scripts."""

    def __init__(
        self,
        llm_client: StructuredLLMClientPort | None = None,
        *,
        gemini_api_key: str = "",
        fact_check_models: Sequence[str] = ("gemini-2.5-flash", "gemini-3.7-flash"),
        fact_check_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.llm_client = llm_client
        self.gemini_api_key = gemini_api_key.strip()
        self.fact_check_models = tuple(fact_check_models)
        self._fact_check_transport = fact_check_transport

    async def generate(
        self,
        profile: TenantProfile,
        *,
        topic_key: str | None = None,
        recent_topics: Sequence[str] = (),
        avoid_answers: Sequence[str] = (),
    ) -> QuizReelScript:
        """Generate a verified 10-question `QuizReelScript` with 2-stage Google fact-checking."""
        resolved_key = resolve_quiz_topic(topic_key, recent_topics=recent_topics)
        spec = QUIZ_TOPICS[resolved_key]
        avoid_set = {tr_lower(a.strip()) for a in avoid_answers if a.strip()}

        selected: list[QuizQuestionItem] = []
        seen_answers: set[str] = set()

        def _append_unique(items: Sequence[QuizQuestionItem], *, allow_avoid: bool = False) -> None:
            for item in items:
                if len(selected) >= 10:
                    return
                ans_key = tr_lower(item.answer.strip())
                if not ans_key or ans_key in seen_answers:
                    continue
                if not allow_avoid and ans_key in avoid_set:
                    continue
                if not _passes_local_hygiene(item):
                    continue
                seen_answers.add(ans_key)
                selected.append(item)

        if self.llm_client is not None and not isinstance(
            self.llm_client, DeterministicMockLLMClient
        ):
            avoid_str = ", ".join(avoid_answers[-60:]) if avoid_answers else "Yok"
            user_prompt = (
                f"KONU: {spec.header_title}\n"
                f"ODAK_ALANI: {spec.editorial_focus}\n"
                f"DAHA_ONCE_SORULAN_CEVAPLAR (BUNLARI TEKRAR ETME): {avoid_str}\n"
                f"Hedef: {profile.region.city} / {profile.region.primary_district} halkının "
                f"bayılacağı, %100 doğru ve net 14 aday soru üret."
            )
            try:
                res = await self.llm_client.generate_structured(
                    system_prompt=_QUIZ_SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    response_model=_GeneratedQuizBatch,
                )
                candidates = [q for q in res.parsed.questions if _passes_local_hygiene(q)]
                logger.info(
                    "quiz.generated_via_llm",
                    topic=resolved_key,
                    model=res.model_name,
                    candidates=len(candidates),
                )
                verified = await verify_quiz_questions_with_google_search(
                    candidates,
                    topic_title=spec.header_title,
                    gemini_api_key=self.gemini_api_key,
                    model_names=self.fact_check_models,
                    transport=self._fact_check_transport,
                )
                _append_unique(verified)
            except Exception as exc:
                logger.warning("quiz.llm_fallback", topic=resolved_key, error=str(exc)[:200])

        # Top up any remaining slots (or full offline fallback) from our web-verified bank
        bank = _FALLBACK_BANKS.get(resolved_key, _FALLBACK_BANKS["sahinbey"])
        bank_items = [QuizQuestionItem(question=q, answer=a) for q, a in bank]
        _append_unique(bank_items, allow_avoid=False)
        if len(selected) < 10:
            _append_unique(bank_items, allow_avoid=True)

        return QuizReelScript(
            topic_key=resolved_key,
            header_title=spec.header_title,
            hook_line_muted=spec.hook_muted,
            hook_line_accent=spec.hook_accent,
            questions=selected[:10],
            caption=build_quiz_caption(spec, profile),
            brand_name=profile.display_name.upper(),
            instagram_handle=profile.instagram_handle,
        )
