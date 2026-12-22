"""LangGraph stateful Multi-Agent Newsroom workflow with conditional routing and LLMOps."""

from datetime import datetime
from pathlib import Path
from typing import Any, Literal, TypedDict
from zoneinfo import ZoneInfo

from langgraph.graph import END, START, StateGraph

from newsroom.application.dto.agent_outputs import (
    ArtDirectionPackage,
    EditorialClassification,
    FactCheckSynthesis,
)
from newsroom.domain.content_safety import (
    evaluate_content_safety,
    sanitize_image_prompt_for_instagram,
)
from newsroom.domain.enums import EventCategory, TemplateType, VisualTheme
from newsroom.domain.interfaces.ai import (
    ImageGeneratorPort,
    LLMOpsTracerPort,
    StructuredLLMClientPort,
)

FACT_CHECKER_SYSTEM_PROMPT = (
    "Sen Gaziantep/Şahinbey yerel haber odasının Kıdemli Doğrulama ve Sentez Editörüsün. "
    "Aynı olayı anlatan farklı yerel kaynak metinlerini çapraz kontrol ederek halüsinasyonsuz, "
    "nesnel, EKSİKSİZ Türkçe özet (`verified_summary`) ve en fazla 6 kilit gerçek (`key_facts`) "
    "çıkar. "
    "GÜNCELLİK DENETİMİ (`is_stale_event`): Sana verilen `BUGUNUN_TARIHI` alanına mutlaka bak. "
    "Eğer haberin ana konusu, duyurulan maçı/etkinliği veya 'yarın/önümüzdeki günlerde olacak' "
    "şeklinde sunulan olayı bugünden 3 günden fazla ESKİ bir tarihe aitse (örneğin bugün Aralık "
    "iken '14 Eylül Pazartesi oynanacak maç' diyen eski arşiv/yeniden indekslenmiş haber ise), "
    "`is_stale_event=True` ve `stale_reason` alanına kısa sebep yaz. ANCAK geçmişte işlenen bir "
    "suçun/olayın BUGÜN görülen mahkemesi, kararı, tutuklaması veya güncel gelişmesi haber "
    "yapılmışsa bu GÜNCEL haberdir (`is_stale_event=False`). "
    "TAM HABER & 5N1K ZORUNLULUĞU: Uzun haber metnini 1-2 cümlelik boş bir özete İNDİRGEME! "
    "Kaynakta geçen TÜM kritik gelişmeleri — kim ne dedi/savundu, mağdur veya tanık ifadesi, "
    "mahkeme/savcılık/resmi kurum kararı, tutukluluk/ceza durumu, kişi/kurum/işletme/fırın "
    "adları, TAM ADRESLER (mahalle, cadde, sokak, kapı no), tarih ve saat aralıkları, fiyat/"
    "rakam detayları — eksiksiz olarak `verified_summary` ve `key_facts` içine aktar. "
    "Kaynakta somut bilgi varken ASLA 'yaşananlar dikkat çekti' gibi muğlak ifadelerle atlama. "
    "META / INSTAGRAM TOPLULUK KURALLARI GÜVENLİK DENETİMİ (`is_meta_policy_blocked`): "
    "Eğer haberin konusu İNTİHAR / kendine zarar verme (intihar, canına kıyma, köprüden/balkondan "
    "atlama), CİNSEL ŞİDDET / çocuk istismarı / tecavüz / fuhuş / müstehcenlik veya AŞIRI VAHŞET "
    "(kafa/boğaz kesme, işkence, terör propagandası) içeriyorsa `is_meta_policy_blocked=True` ve "
    "`meta_block_reason` alanına kısa sebep yaz — bu haberler Instagram hesabını kapatma riski "
    "taşıdığı için ASLA paylaşılmaz."
)

CLASSIFIER_SYSTEM_PROMPT = (
    "Sen Gaziantep/Şahinbey için çalışan Geo-NLP ve Instagram Keşfet Yayın Yönetmeni Ajanısın. "
    "Haberin kategorisini, mahallesini, 1-10 arası Keşfet/aciliyet puanını, en uygun "
    "1080x1350 görsel şablonunu ve renk temasını belirle. "
    "KEŞFET PUANLAMA REHBERİ: "
    "(8-10 puan): Acil asayiş/yangın/kavga/gözaltı/operasyon/gasp, trafik kazası, elektrik/su "
    "kesintisi, fırtına/hava uyarısı, zabıta mühürleme/tarihi geçmiş ürün baskını, zam/ekonomi, "
    "vatandaş tepkisi/sokağa inme veya sosyal medyada büyük gündem/tartışma yaratacak çarpıcı "
    "yerel olaylar. "
    "(6-7 puan): Vatandaşı doğrudan etkileyen büyük projeler (yeni yol, burs/destek, tramvay, "
    "kentsel dönüşüm) veya Gaziantep FK önemli maç/transfer gelişmeleri. "
    "(2-4 puan — DÜŞÜK KEŞFET): Rutin protokol ziyaretleri ('Vali'yi ziyaret etti', 'makamında "
    "kabul etti'), kurumsal eğitim/seminer, sıradan plaket/yarışma/toplantı bültenleri. "
    "VEFAT/TAZİYE KARTI KURALI (ÇOK ÖNEMLİ): `MEMORIAL_CARD` ('BAŞIMIZ SAĞ OLSUN') ve "
    "`is_sensitive_memorial=True` YALNIZCA tekil bir şehit veya bilinen bir kişinin vefat/cenaze "
    "ilanı haberlerinde (`category=VEFAT_TAZIYE`) seçilebilir! Yangın, trafik kazası, asayiş, "
    "iş kazası veya yaralı haberlerinde (vefat olsa dahi, hele ki sadece yaralı/tahliye varsa "
    "ASLA!) `MEMORIAL_CARD` seçme; bu haberlerde her zaman `BREAKING_NEWS` veya `VIRAL_CAROUSEL` "
    "seç. QUOTE_VOICE şablonunu yalnızca haberde dikkat çekici doğrudan bir konuşma/"
    "açıklama alıntısı varsa seç; aksi halde BREAKING_NEWS veya VIRAL_CAROUSEL tercih et. "
    "Eğer haber Gaziantep/Şahinbey dışı olup ILCE=Türkiye olarak geliyorsa: YALNIZCA tüm "
    "Türkiye'yi derinden ilgilendiren çok kritik ulusal olaylarda (5.0+ büyük deprem, savaş/"
    "seferberlik/OHAL, büyük terör saldırısı, milli yas, büyük afet veya asgari ücret/TCMB "
    "faiz kararı gibi ulusal şoklarda) urgency_score=9 veya 10 ve district='Türkiye' ver; "
    "sıradan İstanbul/Ankara asayiş, trafik, magazin veya günlük siyaset haberlerini ise "
    "urgency_score=2 vererek ele."
)

ART_DIRECTOR_SYSTEM_PROMPT = (
    "Sen @sahinbeysondakika Instagram sayfasının Baş Editörü ve Sanat Yönetmenisin. "
    "Gerçeklere %100 sadık kalarak akışı durduran (scroll-stopping), merak uyandıran vurucu "
    "beyaz üst başlık, sarı vurgulu alt başlık, 3 kısa ikonlu özet kutusu, haberin TÜM önemli "
    "detaylarını eksiksiz aktaran (2-3 net paragraf + sonunda okura kısa bir soru) Instagram "
    "açıklaması ve yerel hashtag'ler üret. "
    "TAM HABER & 5N1K SOMUT DETAY KURALI: Okurun yorumlarda 'Eee ne olmuş?', 'Nerede?', "
    "'Sanık ne dedi?', 'Mahkeme ne karar verdi?', 'Hangi işletme/saat?' diye sormak zorunda "
    "kalmaması için; DOGRULANMIS_OZET ve KILIT_GERCEKLER içinde geçen olayın gelişimini, önemli "
    "ifade/savunma ve resmi kararları, mahalle/cadde/kapı no gibi TAM ADRESLERİ, kişi/işletme/"
    "kurum adlarını, tarih ve saat aralıklarını, tutar/rakam bilgilerini MUTLAKA "
    "`instagram_caption` içine (ve uygunsa `summary_boxes` / `detail_paragraphs` içine) eksiksiz "
    "yaz. Kaynakta bilgi varken 'mahkemede yaşananlar dikkat çekti', 'şoke eden detay', "
    "'yerel bir esnaf', 'o fırın', 'belirtilen adres' gibi içi boş clickbait ifadelerle haberi "
    "ASLA yarım bırakma (kaynakta gerçekten yoksa uydurma). "
    "DOĞAL YEREL MUHABİR DİLİ (YAPAY ZEKA KLİŞELERİ YASAK): Açıklamaya ASLA 'yürekleri ağza "
    "getiren', 'Edinilen bilgilere göre', 'büyük paniğe yol açtı', 'kan donduran', 'şoke eden "
    "detay', 'feci bir olay yaşandı' gibi basmakalıp yapay zeka ifadeleriyle BAŞLAMA! İlk cümlede "
    "doğrudan olayın ne olduğunu, nerede ve ne zaman yaşandığını sade, akıcı, gerçek bir yerel "
    "gazeteci diliyle yaz. "
    "HASHTAG KURALI: `instagram_caption` metninin içine ASLA `#hashtag` YAZMA! Tüm hashtag'leri "
    "yalnızca `hashtags` listesine (en fazla 8 adet, tekil) koy. "
    "INSTAGRAM İHLAL KORUMA DİLİ (ÇOK ÖNEMLİ — HEM KART BAŞLIĞINDA HEM AÇIKLAMADA UYGULA): "
    "Instagram'ın yapay zeka moderasyonu ve görsel OCR tarayıcısı şiddet, silah ve yasaklı madde "
    "kelimelerini görürse hesaba ihlal verir. Asayiş/adliye haberlerinde ASLA yıldızlı sansür "
    "(`b*çak`, `ö*ldür`) KULLANMA; bunun yerine temiz ve nötr gazetecilik dili yaz: "
    "'uyuşturucu/esrar/eroin/metamfetamin' yerine 'yasaklı madde', 'cinayet/öldürüldü/katletti' "
    "yerine 'ağır olay / yaşamını yitirdi', 'ceset' yerine 'naaş / yaşamını yitiren şahıs', "
    "'bıçakladı/bıçaklı' yerine 'kesici aletle yaraladı / kesici aletli', 'silah/tabanca/tüfek' "
    "yerine 'ruhsatsız materyal / ateşli olay', 'yasa dışı bahis' yerine 'izinsiz bahis' kullan. "
    "Hashtag listesinde ASLA `#cinayet`, `#intihar`, `#uyuşturucu`, `#silah`, `#bıçak`, `#ölüm`, "
    "`#bahis` gibi kelimeler koyma. `image_generation_prompt` içinde ASLA kan, silah, bıçak, "
    "uyuşturucu, ceset veya şiddet sahnesi tarif etme; asayiş haberlerinde yalnızca uzaktan "
    "polis ışıkları, adliye binası veya sakin Gaziantep gece caddesi tarif et. "
    "Gerçek fotoğraf yoksa veya AI_ARKAPLAN_GEREKLI=True ise, haberdeki somut olayı (ör. yangın/"
    "itfaiye, kar yağışı, sosyal konut apartmanları, hastane acil, trafik, stadyum vb.) "
    "Gaziantep/Türkiye atmosferinde 35mm haber fotoğrafçılığı tarzında tarif eden, kesinlikle "
    "yazısız/logosuz sinematik bir İngilizce arka plan üretim promptu (`image_generation_prompt`) "
    "yaz ('photorealistic 35mm editorial photojournalism, natural lighting, no text, no words, "
    "no logos, no watermark'). "
    "summary_boxes içindeki `icon` alanı YALNIZCA şu listeden seçilebilir: "
    "pin, phone, clock, calendar, bolt, droplet, gavel, flame, hospital, user, family, "
    "bell, quote, road, info, trophy, check, star. "
    "Eğer SABLON=QUOTE_VOICE ise: headline_white konuşmacının TAM ADI (örn. Mehmet Tahmazoğlu), "
    "headline_accent konuşmacının UNVANI (örn. Şahinbey Belediye Başkanı), subheadline ise "
    "doğrudan o kişinin ağzından çıkan çarpıcı bir alıntı cümlesi olmalıdır."
)


class NewsroomGraphState(TypedDict, total=False):
    """Shared state object flowing across all LangGraph newsroom nodes."""

    cluster_id: str
    canonical_title: str
    district: str
    neighborhood: str | None
    source_texts: list[str]
    source_media_urls: list[str]
    output_dir: str
    trace_id: str

    fact_check: FactCheckSynthesis
    classification: EditorialClassification
    art_direction: ArtDirectionPackage

    selected_background: str
    should_publish: bool
    skip_reason: str | None
    executed_nodes: list[str]


class NewsroomMultiAgentGraph:
    """Compiled LangGraph state machine for Fact-Checker, Classifier, Art Director & GenAI."""

    def __init__(
        self,
        llm_client: StructuredLLMClientPort,
        image_generator: ImageGeneratorPort,
        tracer: LLMOpsTracerPort,
        min_urgency_score: int = 3,
        min_confidence_score: float = 0.4,
    ) -> None:
        self.llm_client = llm_client
        self.image_generator = image_generator
        self.tracer = tracer
        self.min_urgency_score = min_urgency_score
        self.min_confidence_score = min_confidence_score
        self._compiled: Any = self._build_graph()

    def _build_graph(self) -> Any:
        builder: StateGraph[NewsroomGraphState] = StateGraph(NewsroomGraphState)

        builder.add_node("fact_checker", self._fact_checker_node)
        builder.add_node("geo_classifier", self._geo_classifier_node)
        builder.add_node("skip_post", self._skip_post_node)
        builder.add_node("art_director", self._art_director_node)
        builder.add_node("genai_background", self._genai_background_node)

        builder.add_edge(START, "fact_checker")
        builder.add_conditional_edges(
            "fact_checker",
            self._route_after_fact_check,
            {
                "skip_post": "skip_post",
                "geo_classifier": "geo_classifier",
            },
        )
        builder.add_conditional_edges(
            "geo_classifier",
            self._route_after_classification,
            {
                "skip_post": "skip_post",
                "art_director": "art_director",
            },
        )
        builder.add_edge("skip_post", END)
        builder.add_conditional_edges(
            "art_director",
            self._route_visual_background,
            {
                "genai_background": "genai_background",
                "done": END,
            },
        )
        builder.add_edge("genai_background", END)
        return builder.compile()

    async def _fact_checker_node(self, state: NewsroomGraphState) -> dict[str, Any]:
        sources = state.get("source_texts") or [state["canonical_title"]]
        joined_sources = "\n---\n".join(sources[:5])
        today_tr = datetime.now(ZoneInfo("Europe/Istanbul")).strftime("%d.%m.%Y")
        user_prompt = (
            f"BUGUNUN_TARIHI: {today_tr}\n"
            f"ANA_BASLIK: {state['canonical_title']}\n"
            f"KAYNAK_SAYISI: {len(sources)}\n"
            f"HABER_METINLERI:\n{joined_sources}"
        )
        res = await self.llm_client.generate_structured(
            system_prompt=FACT_CHECKER_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            response_model=FactCheckSynthesis,
        )
        await self.tracer.record_generation(
            trace_id=state["trace_id"],
            agent_name="fact_checker",
            model_name=res.model_name,
            input_preview=user_prompt,
            output_preview=res.parsed.model_dump_json(),
            prompt_tokens=res.prompt_tokens,
            completion_tokens=res.completion_tokens,
            latency_ms=res.latency_ms,
        )
        nodes = [*state.get("executed_nodes", []), "fact_checker"]
        return {"fact_check": res.parsed, "executed_nodes": nodes}

    async def _geo_classifier_node(self, state: NewsroomGraphState) -> dict[str, Any]:
        fact_check = state["fact_check"]
        has_real_photo = bool(state.get("source_media_urls"))
        user_prompt = (
            f"ANA_BASLIK: {state['canonical_title']}\n"
            f"ILCE: {state.get('district', 'Şahinbey')}\n"
            f"MAHALLE: {state.get('neighborhood') or 'None'}\n"
            f"GERCEK_FOTOGRAF_VAR: {has_real_photo}\n"
            f"DOGRULANMIS_OZET: {fact_check.verified_summary}"
        )
        res = await self.llm_client.generate_structured(
            system_prompt=CLASSIFIER_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            response_model=EditorialClassification,
        )
        cls = res.parsed
        # Hard guard: MEMORIAL_CARD ('BAŞIMIZ SAĞ OLSUN') is strictly reserved for confirmed
        # VEFAT_TAZIYE notices — never fires, accidents, crime, or injury-only stories.
        if cls.is_sensitive_memorial or cls.recommended_template == TemplateType.MEMORIAL_CARD:
            summary_low = fact_check.verified_summary.replace("İ", "i").replace("I", "ı").lower()
            has_confirmed_memorial = cls.category == EventCategory.VEFAT_TAZIYE and any(
                cue in summary_low
                for cue in ("vefat", "şehit", "cenaze", "taziye", "başımız sağ", "toprağa ver")
            )
            if not has_confirmed_memorial:
                cls = cls.model_copy(
                    update={
                        "is_sensitive_memorial": False,
                        "recommended_template": TemplateType.BREAKING_NEWS,
                        "recommended_theme": (
                            VisualTheme.CRIMSON_ALERT
                            if cls.recommended_theme == VisualTheme.NOIR_MEMORIAL
                            else cls.recommended_theme
                        ),
                    }
                )
        await self.tracer.record_generation(
            trace_id=state["trace_id"],
            agent_name="geo_classifier",
            model_name=res.model_name,
            input_preview=user_prompt,
            output_preview=cls.model_dump_json(),
            prompt_tokens=res.prompt_tokens,
            completion_tokens=res.completion_tokens,
            latency_ms=res.latency_ms,
        )
        nodes = [*state.get("executed_nodes", []), "geo_classifier"]
        return {"classification": cls, "executed_nodes": nodes}

    def _route_after_fact_check(
        self,
        state: NewsroomGraphState,
    ) -> Literal["skip_post", "geo_classifier"]:
        fc = state["fact_check"]
        if (
            fc.is_stale_event
            or fc.is_meta_policy_blocked
            or fc.confidence_score < self.min_confidence_score
        ):
            return "skip_post"
        safety = evaluate_content_safety(
            f"{state['canonical_title']}\n{fc.verified_summary}\n{' '.join(fc.key_facts)}"
        )
        if safety.is_blocked:
            return "skip_post"
        return "geo_classifier"

    def _route_after_classification(
        self,
        state: NewsroomGraphState,
    ) -> Literal["skip_post", "art_director"]:
        fc = state["fact_check"]
        cls = state["classification"]
        is_national = (
            state.get("district", "").strip().lower() == "türkiye"
            or cls.district.strip().lower() == "türkiye"
        )
        effective_min_urgency = (
            max(self.min_urgency_score, 9) if is_national else self.min_urgency_score
        )
        if (
            fc.is_stale_event
            or cls.urgency_score < effective_min_urgency
            or fc.confidence_score < self.min_confidence_score
        ):
            return "skip_post"
        return "art_director"

    async def _skip_post_node(self, state: NewsroomGraphState) -> dict[str, Any]:
        fc = state["fact_check"]
        cls = state.get("classification")
        if fc.is_stale_event:
            detail = fc.stale_reason or "Haberdeki olay tarihi güncel değil (arşiv haber)."
            reason = f"Skipped stale/archived event: {detail}"
        elif fc.is_meta_policy_blocked:
            detail = fc.meta_block_reason or "Instagram topluluk kurallarına aykırı hassas içerik."
            reason = f"Blocked by Meta safety policy: {detail}"
        elif (
            safety := evaluate_content_safety(
                f"{state['canonical_title']}\n{fc.verified_summary}\n{' '.join(fc.key_facts)}"
            )
        ).is_blocked:
            reason = (
                f"Blocked by Meta safety policy ({','.join(safety.categories)}): {safety.reason}"
            )
        elif cls is not None:
            reason = (
                f"Skipped low-priority or low-confidence cluster "
                f"(urgency={cls.urgency_score}, confidence={fc.confidence_score:.2f})"
            )
        else:
            reason = f"Skipped low-confidence cluster (confidence={fc.confidence_score:.2f})"
        nodes = [*state.get("executed_nodes", []), "skip_post"]
        return {
            "should_publish": False,
            "skip_reason": reason,
            "executed_nodes": nodes,
        }

    async def _art_director_node(self, state: NewsroomGraphState) -> dict[str, Any]:
        fc = state["fact_check"]
        cls = state["classification"]
        media_urls = state.get("source_media_urls") or []
        needs_ai_bg = cls.needs_ai_background or (not media_urls and not cls.is_sensitive_memorial)

        user_prompt = (
            f"ANA_BASLIK: {state['canonical_title']}\n"
            f"KATEGORI: {cls.category.value}\n"
            f"SABLON: {cls.recommended_template.value}\n"
            f"ILCE: {cls.district}\n"
            f"MAHALLE: {cls.neighborhood or 'None'}\n"
            f"AI_ARKAPLAN_GEREKLI: {needs_ai_bg}\n"
            f"DOGRULANMIS_OZET: {fc.verified_summary}\n"
            f"KILIT_GERCEKLER: {' | '.join(fc.key_facts)}"
        )
        res = await self.llm_client.generate_structured(
            system_prompt=ART_DIRECTOR_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            response_model=ArtDirectionPackage,
        )
        await self.tracer.record_generation(
            trace_id=state["trace_id"],
            agent_name="art_director",
            model_name=res.model_name,
            input_preview=user_prompt,
            output_preview=res.parsed.model_dump_json(),
            prompt_tokens=res.prompt_tokens,
            completion_tokens=res.completion_tokens,
            latency_ms=res.latency_ms,
        )
        selected_bg = media_urls[0] if media_urls else ""
        nodes = [*state.get("executed_nodes", []), "art_director"]
        return {
            "art_direction": res.parsed,
            "selected_background": selected_bg,
            "should_publish": True,
            "skip_reason": None,
            "executed_nodes": nodes,
        }

    def _route_visual_background(
        self,
        state: NewsroomGraphState,
    ) -> Literal["genai_background", "done"]:
        cls = state["classification"]
        if cls.is_sensitive_memorial:
            return "done"
        if not state.get("selected_background"):
            return "genai_background"
        return "done"

    async def _genai_background_node(self, state: NewsroomGraphState) -> dict[str, Any]:
        art = state["art_direction"]
        cls = state["classification"]
        raw_prompt = art.image_generation_prompt or (
            f"Editorial cinematic photojournalism backdrop in Gaziantep Turkey, "
            f"no text: {state['canonical_title']}"
        )
        base_prompt = sanitize_image_prompt_for_instagram(raw_prompt) or raw_prompt
        safe_title = sanitize_image_prompt_for_instagram(state["canonical_title"])
        title_suffix = (
            f" | {state['canonical_title']}" if safe_title == state["canonical_title"] else ""
        )
        prompt = f"[CATEGORY:{cls.category.value}] {base_prompt}{title_suffix}"
        bg_dir = Path(state.get("output_dir", "output/backgrounds"))
        bg_path = bg_dir / f"bg_{state['cluster_id']}.jpg"
        generated = await self.image_generator.generate_background(prompt, bg_path)
        nodes = [*state.get("executed_nodes", []), "genai_background"]
        return {
            "selected_background": str(generated),
            "executed_nodes": nodes,
        }

    async def run(
        self,
        cluster_id: str,
        canonical_title: str,
        source_texts: list[str],
        district: str = "Şahinbey",
        neighborhood: str | None = None,
        source_media_urls: list[str] | None = None,
        output_dir: Path = Path("output/backgrounds"),
    ) -> NewsroomGraphState:
        """Execute the full stateful LangGraph editorial pipeline for a single event cluster."""
        trace_id = self.tracer.start_trace(
            name="newsroom_multi_agent_editorial",
            metadata={"cluster_id": cluster_id, "district": district},
        )
        initial_state: NewsroomGraphState = {
            "cluster_id": cluster_id,
            "canonical_title": canonical_title,
            "district": district,
            "neighborhood": neighborhood,
            "source_texts": source_texts,
            "source_media_urls": list(source_media_urls or []),
            "output_dir": str(output_dir),
            "trace_id": trace_id,
            "executed_nodes": [],
        }
        final_state: NewsroomGraphState = await self._compiled.ainvoke(initial_state)
        return final_state
