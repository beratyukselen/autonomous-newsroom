# 🚀 Autonomous Newsroom — Multi-Agent AI News Intelligence & Media Engine

> [!IMPORTANT]
> **Proje Vizyonu:** Herhangi bir yerel veya sektörel medya operasyonunu (ilk canlı tenant olarak `@sahinbeysondakika` - Gaziantep/Şahinbey) konfigürasyon tabanlı (`configs/profiles/sahinbey.yaml`) uçtan uca otonomlaştıran; **AI Engineer / Data Engineer / Backend Engineer** mülakatlarında kurumsal üretim (production-grade) kalitesini kanıtlayan, **Multi-Agent AI, Semantic Deduplication (Vector DB), Computer Vision, Programmatic Design ve Geo-NLP Veri Analitiği** barındıran referans bir mühendislik projesi.

---

## 1. CV ve Portfolyo Konumlandırması

Bu projeyi GitHub ve CV'nde **"Instagram Botu"** olarak değil, **"Autonomous Multi-Agent Local News Intelligence & Programmatic Media Engine"** olarak konumlandıracağız.

| Mühendislik Disiplini | Projede Karşılığı (Mülakatta Anlatılacak Hikaye) |
| :--- | :--- |
| **AI / LLM Engineering** | **LangGraph** ile durum bilgili (stateful) Multi-Agent iş akışı, **PydanticAI** ile %100 tip güvenli JSON çıktıları, **Langfuse** ile token/maliyet/gecikme izleme (LLMOps). |
| **NLP & Vector Search** | Farklı haber kaynaklarından gelen aynı olayların **BGE-M3 / OpenAI Embeddings** ve **PostgreSQL `pgvector`** kullanılarak kosinüs benzerliği + zamansal pencereleme ile tekilleştirilmesi (**Semantic Deduplication**) ve çoklu kaynaktan sentezlenmesi (**Multi-Document RAG**). |
| **Computer Vision & GenAI** | Gerçek olay fotoğraflarında **YOLOv11 / OpenCV** ile odak noktası tespiti ve akıllı kadrajlama (**Smart Auto-Crop**); görseli olmayan haberlerde **Flux.1 / Imagen 3** ile bağlama uygun arka plan üretimi; **Playwright + HTML/TailwindCSS** ile 1080×1350px dinamik infografik render motoru. |
| **Data Engineering (ETL)** | **FastAPI + Celery + Redis** ile hata toleranslı, asenkron veri toplama boru hattı (Resmi kurumlar, RSS, yerel basın, sosyal medya/Telegram kaynakları). |
| **Data Analytics & Science** | Haber metinlerinden **NER (Named Entity Recognition)** ile Şahinbey mahalle bazlı olay haritası (**Geo-Analytics Heatmap**) çıkarımı ve **Instagram Graph Insights API** verileriyle hangi şablon/saat/kategorinin keşfete düştüğünü analiz eden **Streamlit BI Dashboard**. |
| **Software Engineering** | **Clean / Hexagonal Architecture**, Strict Type Checking (`mypy`), Linter/Formatter (`ruff`), `uv` paket yönetimi, **Docker Compose**, **GitHub Actions CI/CD** ve **GitFlow** branch disiplini. |

---

## 2. Uçtan Uca Sistem Mimarisi

### 2.1. Genel Veri ve Ajan Akış Mimarisi

```mermaid
flowchart TD
    subgraph Sources["1. Multi-Source Ingestion Layer (Veri Kaynakları)"]
        S1["🏥 Resmi Kurumlar\n(Gaziantep Eczacı Odası, Toroslar EDAŞ, GASKİ, MGM)"]
        S2["📰 Haber Siteleri & Ajanslar\n(Google News RSS, Yerel Basın, Crawl4AI)"]
        S3["📱 Sosyal Medya & İhbar\n(Telegram Kanalları / X Scraper)"]
    end

    subgraph ETL["2. Async ETL & Deduplication Engine"]
        Q["⚡ Redis & Celery Queue\n(Scheduler & Task Workers)"]
        NORM["🧹 Text Normalizer & Cleaner"]
        EMB["🧬 Embedding Service\n(BGE-M3 / text-embedding-3-small)"]
        PGV[("🗄️ PostgreSQL + pgvector\n(Haberler, Vektörler, Analitik)")]
        DEDUP{"🔍 Semantic Deduplication\n(Cosine Sim > 0.82?)"}
    end

    subgraph Agents["3. LangGraph Multi-Agent Newsroom"]
        A1["🕵️‍♂️ Verifier & Merger Agent\n(Çoklu Kaynak Doğrulama & Sentez)"]
        A2["✍️ Chief Editor Agent\n(Başlık, Vurgulu Kelimeler, Alt Kutular, Caption)"]
        A3["📍 Geo-NLP & Classifier Agent\n(Mahalle, Kategori, Sentiment, Önem Skoru)"]
        A4["🎨 Art Director Agent\n(Şablon Seçimi, İkonlar, Görsel Kararı)"]
        LF["📊 Langfuse LLMOps\n(Trace, Cost & Prompt Monitoring)"]
    end

    subgraph Visual["4. Hybrid Visual Engine (1080x1350)"]
        V1["👁️ Computer Vision (OpenCV/YOLO)\n(Smart Auto-Crop & Inset Yüz/Detay Kırpma)"]
        V2["🖼️ GenAI Background (Flux.1 / Imagen)\n(Fotoğraf Yoksa Sinematik Arka Plan)"]
        V3["🎭 Playwright HTML/Tailwind Renderer\n(Nöbetçi Eczane / Kesinti / Son Dakika Şablonu)"]
    end

    subgraph Publish["5. Human-in-the-Loop & Distribution"]
        TG["💬 Telegram Editör Botu\n(Onay / Düzenle / Görsel Yenile / Otomatik Rutin)"]
        IG["📸 Meta Instagram Graph API\n(Resmi Feed, Carousel & Story Paylaşımı)"]
    end

    subgraph Analytics["6. Data Science & BI Layer"]
        INS["📈 Instagram Insights Collector\n(Erişim, Kaydetme, Keşfet Oranı)"]
        DASH["🗺️ Streamlit Analytics Dashboard\n(Şahinbey Mahalle Isı Haritası & A/B Analizi)"]
    end

    S1 & S2 & S3 --> Q --> NORM --> EMB
    EMB <--> PGV
    EMB --> DEDUP
    DEDUP -- "Yeni Olay veya Güncelleme" --> A1
    DEDUP -- "Mükerrer (Zaten Paylaşıldı)" --> PGV
    A1 --> A2 --> A3 --> A4
    A1 & A2 & A3 & A4 -.-> LF
    A4 --> V1 & V2 --> V3
    V3 --> TG
    TG -- "Editör Onayı veya Rutin Zamanlayıcı" --> IG
    IG --> INS --> PGV --> DASH
```

---

### 2.2. Haber İşleme ve Onay Sekans Diyagramı

```mermaid
sequenceDiagram
    autonumber
    participant C as Celery Beat / Scraper
    participant D as Deduplicator (pgvector)
    participant LG as LangGraph Agents
    participant VE as Visual Engine (Playwright)
    participant TB as Telegram Editor Bot
    participant IG as Instagram Graph API

    C->>D: Yeni haber metni + kaynak görselleri ilet
    D->>D: Embedding üret ve son 24 saatlik haberlerle karşılaştır
    alt Benzerlik > 0.82 ve Zaten Yayında
        D-->>C: Mükerrer olarak işaretle, kaynak linkini mevcut olaya ekle
    else Yeni Haber (veya Rutin Veri: Eczane/Elektrik)
        D->>LG: Olayı Multi-Agent hattına gönder
        LG->>LG: 1. Haberi doğrula & özetle
        LG->>LG: 2. Mahalle (NER), kategori ve önem derecesini çıkar
        LG->>LG: 3. Başlık (Sarı/Kırmızı vurgu), 3 alt madde ve ikonları JSON olarak üret
        LG->>VE: Yapılandırılmış tasarım verisini (JSON) ve fotoğrafı gönder
        VE->>VE: OpenCV ile akıllı kırpma (veya AI görsel üretimi) + HTML/CSS -> PNG render
        VE->>TB: 1080x1350 PNG + Caption + Kaynak Linklerini Telegram'a gönder
        alt Rutin Görev (Nöbetçi Eczane / Planlı Kesinti)
            TB->>IG: Doğrudan zamanlanan saatte otomatik yayınla
        else Son Dakika / Asayiş Haberi
            TB-->>TB: Editör [✅ Paylaş] / [🎨 Yenile] / [✏️ Düzenle] butonuna basar
            TB->>IG: Resmi Graph API üzerinden paylaşımı gerçekleştir
        end
    end
```

---

### 2.3. Veritabanı ve Vektör Şeması (ER Diagram)

```mermaid
erDiagram
    NEWS_SOURCES ||--o{ RAW_ARTICLES : provides
    EVENT_CLUSTERS ||--o{ RAW_ARTICLES : groups
    EVENT_CLUSTERS ||--o{ GENERATED_POSTS : produces
    GENERATED_POSTS ||--o{ POST_METRICS : tracks

    NEWS_SOURCES {
        uuid id PK
        string name "Örn: Toroslar EDAŞ, Eczacı Odası, İHA"
        string source_type "RSS, SCRAPER, TELEGRAM, API"
        string base_url
        int trust_score "1-100 güvenilirlik puanı"
        boolean is_active
    }

    RAW_ARTICLES {
        uuid id PK
        uuid source_id FK
        uuid cluster_id FK
        string external_id "URL hash veya mesaj ID"
        string title
        text content
        jsonb media_urls "Kaynak fotoğraf/video URL listesi"
        vector embedding "1536 veya 1024 boyutlu pgvector"
        timestamp published_at
        timestamp scraped_at
    }

    EVENT_CLUSTERS {
        uuid id PK
        string canonical_title
        string category "ASAYIS, ELEKTRIK, ECZANE, BELEDIYE, TRAFIK, EKONOMI, HAVA"
        string district "Şahinbey, Şehitkamil, Merkez vb."
        string neighborhood "Karataş, Güneykent, Türktepe vb. (NER)"
        float latitude
        float longitude
        int urgency_score "1-10"
        string status "NEW, PROCESSING, PENDING_APPROVAL, PUBLISHED, REJECTED"
        timestamp first_seen_at
        timestamp updated_at
    }

    GENERATED_POSTS {
        uuid id PK
        uuid cluster_id FK
        string template_type "BREAKING_NEWS, PHARMACY_DUTY, POWER_OUTAGE, INFOGRAPHIC"
        jsonb template_payload "Başlık, sarı/kırmızı kelimeler, 3 alt kutu, ikonlar"
        string rendered_image_path
        text caption
        string instagram_media_id
        string approval_status "AUTO_APPROVED, APPROVED, REJECTED"
        timestamp published_at
    }

    POST_METRICS {
        uuid id PK
        uuid post_id FK
        int impressions
        int reach
        int likes
        int comments
        int saves
        int shares
        float engagement_rate
        timestamp collected_at
    }
```

---

## 3. Teknoloji Yığını (Sektör Standartları)

| Katman | Seçilen Teknoloji | Neden Bu Teknoloji? (Mühendislik Gerekçesi) |
| :--- | :--- | :--- |
| **Dil & Paket Yöneticisi** | **Python 3.12 + `uv`** | Python AI/Data ekosisteminin lideri; `uv` (Rust tabanlı) `pip` ve `poetry`'den 10-100x daha hızlı ve modern standart. |
| **Kod Kalitesi & Test** | **`ruff`, `mypy`, `pytest`, `pre-commit`** | Her commit öncesi sıfır lint hatası, %100 tip kontrolü (`strict mode`) ve otomatik birim/entegrasyon testleri. |
| **API & Backend** | **FastAPI + Pydantic v2 + SQLAlchemy 2.0 (Async)** | Yüksek performanslı asenkron I/O, otomatik OpenAPI (Swagger) dokümantasyonu ve tip güvenliği. |
| **Veritabanı & Vektör** | **PostgreSQL 16 + `pgvector` + Alembic** | İlişkisel veri, JSONB ve vektör aramasını (HNSW indeksi ile) tek bir ACID uyumlu motorda birleştirir. |
| **Görev Kuyruğu** | **Celery + Redis** | Periyodik taramalar (Nöbetçi eczane, kesintiler, RSS) ve ağır görsel render işlemlerini arka planda asenkron çalıştırır. |
| **Multi-Agent & LLM** | **LangGraph + PydanticAI + LiteLLM** | Karmaşık ajan döngülerini durum makinesi (state graph) olarak yönetir; Gemini 2.5 Pro/Flash ve OpenAI modelleri arasında tek satırla geçiş sağlar. |
| **LLMOps & Gözlem** | **Langfuse (Self-Hosted veya Cloud)** | Her haber için hangi ajanın kaç token harcadığını, hangi promptun ne ürettiğini ve hata oranlarını canlı izler. |
| **Görsel Render Motoru** | **Playwright + Jinja2 + TailwindCSS** | `@sahinbeysondakika` görsel kimliğini piksel hassasiyetinde HTML/CSS olarak tasarlayıp `1080x1350` PNG çıktısı alır. |
| **Computer Vision & AI Görsel** | **OpenCV + YOLOv11 + Flux.1 / Imagen 3** | Haber fotoğraflarında yüz/araç/olay tespitiyle akıllı kırpma (`Smart Auto-Crop`) ve görselsiz haberler için fotogerçekçi arka plan üretimi. |
| **Onay & Yayın** | **aiogram 3.x (Telegram) + Meta Graph API** | Telegram üzerinden interaktif inline butonlarla Human-in-the-Loop kontrolü ve sıfır ban riskli resmi Instagram yayını. |
| **Veri Analizi & BI** | **Streamlit + Polars/Pandas + Plotly + PyDeck** | Şahinbey mahalle bazlı olay ısı haritası ve Instagram etkileşim analitiği sunan interaktif veri bilimi paneli. |

---

## 4. Clean Architecture Klasör Yapısı

Proje, kurumsal yazılım standartlarına uygun olarak **katmanlı (Domain-Driven / Clean Architecture)** bir yapıda kurgulanacaktır:

```text
autonomous-newsroom/
├── .github/
│   ├── workflows/
│   │   ├── ci.yml                  # Ruff, Mypy, Pytest otomatik kontrolü
│   │   └── release.yml             # Semantic Versioning & Docker build
│   └── PULL_REQUEST_TEMPLATE.md
├── configs/
│   └── profiles/
│       └── sahinbey.yaml           # Bölge, mahalleler, kaynaklar ve marka görsel kimlik profili
├── docker/
│   ├── Dockerfile.api
│   ├── Dockerfile.worker
│   └── Dockerfile.dashboard
├── docs/
│   ├── ARCHITECTURE.md
│   ├── ADR/                        # Architecture Decision Records (Mülakatlarda çok değerlidir)
│   └── RUNBOOK.md
├── migrations/                     # Alembic veritabanı migrasyonları
├── src/
│   └── newsroom/
│       ├── core/                   # Config (Pydantic Settings), Logging (Structlog), Security
│       ├── domain/                 # Saf iş kuralları, Entity'ler, Değer Nesneleri (Value Objects)
│       │   ├── entities/
│       │   ├── enums/
│       │   └── interfaces/         # Repository & Service soyutlamaları (Ports)
│       ├── application/            # Use-Case'ler ve Orkestrasyon
│       │   ├── use_cases/
│       │   └── dto/
│       ├── infrastructure/         # Dış dünya adaptörleri (Adapters)
│       │   ├── db/                 # SQLAlchemy modelleri, pgvector repository'leri
│       │   ├── scrapers/           # Eczane, Toroslar EDAŞ, RSS, Crawl4AI, Telegram
│       │   ├── ai/                 # LangGraph ajanları, Embeddings, Prompt şablonları
│       │   ├── vision/             # OpenCV Smart Crop, YOLO, Flux/Imagen istemcisi
│       │   ├── renderer/           # Playwright HTML-to-PNG motoru ve Jinja2 şablonları
│       │   └── publishers/         # Meta Instagram Graph API & Telegram Bot (aiogram)
│       ├── workers/                # Celery görevleri ve zamanlanmış (Beat) işler
│       └── api/                    # FastAPI endpoint'leri (Healthcheck, Webhook, Manuel Tetikleme)
├── templates/                      # @sahinbeysondakika HTML/Tailwind görsel şablonları
│   ├── assets/                     # Logo, ikon setleri, fontlar (Montserrat/Inter/Anton)
│   ├── breaking_news.html          # Son dakika (Büyük başlık + yuvarlak inset + 3 alt kutu)
│   ├── pharmacy_duty.html          # Şahinbey Nöbetçi Eczaneler tablosu
│   ├── power_outage.html           # Bugün Şahinbey'de Elektrik Kesintileri tablosu
│   └── comparison_card.html        # Zam / Tarife karşılaştırma kartı
├── analytics_app/                  # Streamlit Veri Analizi ve BI Dashboard
│   ├── Home.py
│   └── pages/
│       ├── 1_🗺️_Sahinbey_Olay_Haritasi.py
│       ├── 2_📈_Instagram_Kesfet_Analitigi.py
│       └── 3_🤖_LLMOps_Ajan_Performansi.py
├── tests/
│   ├── unit/
│   ├── integration/
│   └── e2e/
├── .env.example
├── .pre-commit-config.yaml
├── docker-compose.yml
├── Makefile                        # Tek komutla çalıştırma (make up, make test, make lint)
├── pyproject.toml                  # uv, ruff, mypy, pytest konfigürasyonları
└── README.md                       # Mimari diyagramlar ve ekran görüntüleriyle vitrin README
```

---

## 5. Git, GitHub ve Mühendislik Disiplini

Projeyi ilk günden itibaren gerçek bir teknoloji şirketindeki ekip standartlarında yöneteceğiz:

### 5.1. Branch Stratejisi (GitFlow Lite)
* `main`: Her zaman çalışır durumda olan, testlerden geçmiş kararlı (production) dal. Doğrudan commit atılmaz.
* `develop`: Entegrasyon dalı. Tamamlanan özellikler önce buraya birleştirilir (merge).
* **Özellik ve Görev Dalları:**
  * `feat/<faz>-<ozellik>` → Örn: `feat/p1-playwright-render-engine`, `feat/p2-pharmacy-scraper`, `feat/p3-pgvector-dedup`
  * `fix/<hata-adi>` → Örn: `fix/edas-timeout-handling`
  * `docs/<dokuman>` → Örn: `docs/architecture-diagrams`
  * `chore/<altyapi>` → Örn: `chore/github-actions-ci`

### 5.2. Conventional Commits Standardı
Git geçmişin bir İK veya Senior Mühendis tarafından incelendiğinde tertemiz görünecek:
* `feat(renderer): add 1080x1350 breaking news HTML template with inset photo`
* `feat(ingestion): implement Gaziantep Chamber of Pharmacists daily scraper`
* `feat(ai): build LangGraph multi-agent workflow for headline and bullet extraction`
* `test(dedup): add unit tests for cosine similarity threshold edge cases`

### 5.3. Otomatik Kalite Kapıları (Quality Gates)
Her `git push` ve Pull Request işleminde **GitHub Actions** otomatik olarak:
1. `ruff check .` ve `ruff format --check .` (Kod stili ve temizliği)
2. `mypy src` (Tip güvenliği kontrolü)
3. `pytest` (Birim ve entegrasyon testleri)
adımlarını koşacak. Yeşil tik almayan hiçbir kod `main` dalına girmeyecek.

---

## 6. Adım Adım Geliştirme Fazları (Yol Haritası)

### 🏁 Faz 0: Repo Kurulumu, Mimari İskelet ve DevOps Altyapısı
* [x] Yeni proje dizininin ve GitHub reposunun oluşturulması (`main` ve `develop` branch kurulumu).
* [x] `uv`, `pyproject.toml`, `ruff`, `mypy`, `pytest`, `pre-commit` ve `Makefile` yapılandırması.
* [x] `docker-compose.yml` ile **PostgreSQL (`pgvector/pgvector:pg16`)**, **Redis** ve **Langfuse** servislerinin ayağa kaldırılması.
* [x] **FastAPI** temel iskeleti, **SQLAlchemy 2.0 + Alembic** ile ilk veritabanı şemasının (`news_sources`, `raw_articles`, `event_clusters`, `generated_posts`, `post_metrics`) oluşturulması.
* [x] **GitHub Actions CI** (`ci.yml`) hattının devreye alınması.

### 🎨 Faz 1: Hibrit Görsel Üretim Motoru (`@sahinbeysondakika` Tasarım Sistemi)
* [x] Ekran görüntülerindeki tasarım DNA'sının piksel hassasiyetinde **HTML5 + CSS/Tailwind + Jinja2** modüler şablonlarının kodlanması (`1080x1350` 4:5 Instagram portre oranı + 5 dinamik renk teması):
  1. **Şahinbey Nöbetçi Eczaneler Kartı (`pharmacy_duty.html`)** (7 ve 8 eczaneye göre esneyen akıllı ızgara, 3D E-Eczane tabelası, Gaziantep silüeti).
  2. **Planlı Elektrik & GASKİ Su Kesintileri Kartı (`power_outage.html`)** (Toroslar EDAŞ kehribar & GASKİ mavi tema desteği, otomatik çoklu slayt `1/2`, `DEVAM 2/2` sayfalama).
  3. **Son Dakika Olay Kartı (`breaking_news.html`)** (Arka plan fotoğrafı, dairesel `inset` detay fotoğrafı, sarı/kırmızı/beyaz vurgulu dev başlık, ikonlu özet kutuları).
  4. **Karşılaştırma / Bilgilendirme Kartı (`comparison_card.html`)** (Toplu taşıma zammı vb. öncesi/sonrası kutuları ve günlük maliyet cam paneli).
  5. **Viral 2'li Carousel (`viral_carousel.html`), Vatandaş İhbarı (`quote_voice.html`) & Siyah-Gümüş Taziye (`memorial_card.html`)** şablonları.
* [x] **Playwright Render Servisi:** JSON/Pydantic DTO verisini alıp şablonu dolduran, Base64 yerel medya çözümleyen ve yüksek kaliteli PNG listesi üreten servisin yazılması.
* [x] **OpenCV Smart Auto-Crop:** Haberdeki yatay fotoğrafları dikey (`4:5`) veya dairesel (`1:1 inset`) şablona oturturken yüz öncelikli ve Sobel görsel yoğunluk (saliency) yedekli akıllı kadrajlama modülü.

### 🕷️ Faz 2: Multi-Source Veri Toplama (Ingestion Pipeline)
* [x] **Rutin Veri Scraper'ları:**
  * Gaziantep Eczacı Odası (`gaziantepeo.org.tr/nobetci-eczaneler`) → Şahinbey nöbetçi eczanelerini çeken, Türkçe `tr_upper` ve telefon numarası normalizasyonu yapan canlı modül (`GaziantepPharmacyScraper`).
  * GASKİ Resmi API (`gaski.gov.tr/api/kesinti_list.php`) → Şahinbey su kesintilerini anlık çeken `GaskiWaterOutageScraper` (`OCEAN_CIVIC` tema).
  * Toroslar EDAŞ Basın Bülteni Akışı → Açık RSS + `PowerOutageBulletinParser` (CAPTCHA atlatmadan etik bülten işleme).
* [x] **Haber & Belediye Scraper'ları:**
  * `Gaziantep 27`, `Gaziantep Pusula`, `Olay Medya`, `Telgraf` ve `Google News RSS` (`Şahinbey`, `Gaziantep son dakika`) akışlarını hata izolasyonlu `asyncio.gather` ile paralel çeken `RssFeedScraper` & `MultiSourceIngestionOrchestrator`.
  * Şahinbey Belediyesi (`sahinbey.bel.tr`, `iso-8859-9` karakter setli) resmi haber & duyuru çekicisi (`SahinbeyMunicipalityScraper`).
* [x] **Idempotent DB Repository & Celery Beat Zamanlayıcı:** PostgreSQL `ON CONFLICT DO NOTHING` tabanlı `SqlAlchemyIngestionRepository`, `IngestNewsUseCase` ve `sahinbey.yaml` profilinden `17:30` eczane, `08:00` kesinti ve `5 dk` haber taraması zamanlayan Celery Beat hattı.

### 🧠 Faz 3: Vektör Veritabanı & Semantic Deduplication (Mükerrer Eleme)
* [x] **Embedding Pipeline:** Çekilen her haberin başlık + ilk paragrafının **Gemini (`gemini-embedding-001`)** / **OpenAI (`text-embedding-3-small`)** (ve çevrimdışı testler için Türkçe karakter n-gram `LocalHashEmbeddingProvider`) ile `1536` boyutlu L2-normalize vektöre dönüştürülmesi (`embeddings.py`).
* [x] **Semantic Deduplication & Clustering:**
  * Son 24 saat içindeki `event_clusters` kayıtlarıyla PostgreSQL `pgvector` HNSW (`<=>` Cosine Distance) üzerinden **Cosine Similarity** sorgusu (`SqlAlchemyVectorClusterRepository`).
  * Benzerlik `>= 0.82` ise mükerrer olarak işaretlenip yeni kaynağın mevcut olaya bağlanması (`SemanticDeduplicationUseCase` & `newsroom.deduplicate_articles` Celery görevi).
  * Çift anlamlı Türkçe mahalle adlarında (*Vatan/Vatandaş, Güneş/Güneş Enerjisi, Cumhuriyet/Başsavcılık*) yanlış eşleşmeleri engelleyen **Coğrafi Uygunluk Filtresi & Mahalle Koordinat Çıkarıcı (`GeoRelevanceFilter`)**.

### 🤖 Faz 4: LangGraph Multi-Agent Newsroom & AI Görsel Üretimi
* [x] **LangGraph İş Akışı (`NewsroomMultiAgentGraph`):**
  1. **Fact-Checker & Synthesizer Agent:** Aynı olayı anlatan 1-5 farklı yerel kaynağı birleştirip doğrulanmış, halüsinasyonsuz özeti ve güven skorunu çıkarır (`FactCheckSynthesis`).
  2. **Geo-NLP & Classifier Agent:** Mahalle, kategori, 1-10 aciliyet puanı, şablon ve renk temasını belirler (`EditorialClassification`); düşük öncelikli/reklam içerikleri erken çıkışla (`skip_post`) eler ve vefat haberlerinde zorunlu `NOIR_MEMORIAL` güvenliğini uygular.
  3. **Editorial & Art Director Agent:** Pydantic şemasıyla (`ArtDirectionPackage`) beyaz/sarı başlık, 3 ikonlu özet kutusu, Instagram açıklaması ve hashtag'leri üretir (`ProducePostFromClusterUseCase`).
* [x] **GenAI Fallback Görsel Üretimi:** Haberde gerçek fotoğraf yoksa **Google Imagen 3 (`ImagenBackgroundGenerator`)** veya çevrimdışı modda atmosferik stüdyo arka planı (`LocalAtmosphericBackgroundGenerator`) üretilmesi.
* [x] **Langfuse LLMOps Entegrasyonu:** Tüm ajan çağrılarının token, gecikme ve girdi/çıktı izlerinin fail-open `LangfuseHttpTracer` ile kayıt altına alınması (`Gemini`, `OpenAI` ve çevrimdışı `DeterministicMockLLMClient` otomatik fabrika seçimi).

### 📲 Faz 5: Telegram Editör Botu (Human-in-the-Loop) & Resmi Instagram API
* [x] **Günlük Yayın Kotası & Keşfet Sıralama Motoru (`domain/rules.py`, `sahinbey.yaml`):**
  * **5 AI Seçkin Haber + 1 Sabit Nöbetçi Eczane** politikası (`max_daily_ai_posts=5`, `include_daily_pharmacy=True`), 0–100 arası şeffaf **Explore Priority Score** (aciliyet + çoklu kaynak teyidi + gerçek fotoğraf + mahalle eşleşmesi), 120 dk anti-cannibalization soğuma süresi, kategori başına günde en fazla 2 gönderi çeşitlilik koruması ve `aciliyet >= 9` için otomatik **Breaking Override**.
* [x] **Telegram Editör Botu (`aiogram 3.x` — `telegram_bot.py`, `scripts/run_telegram_bot.py`):**
  * Üretilen tekli veya çok slaytlı 1080×1350 görselleri, Keşfet skorunu, kaynak linklerini ve HTML-güvenli açıklamayı yalnızca yetkili editör `chat_id`'sine gönderir.
  * 64-byte Telegram sınırına uygun kompakt `EditorActionCallback` ile 5 interaktif buton: `[✅ Hemen Paylaş]`, `[⏰ Sıraya Ekle]`, `[🎨 Görseli Yenile]`, `[✏️ Başlığı Düzenle]`, `[❌ Reddet]` + `/status` günlük kota özeti ve session-scoped `make bot` çalıştırıcısı.
* [x] **Meta Instagram Graph API v21 Publisher & Planlı Yayın Kuyruğu (`instagram.py`, `publishing.py`):**
  * `Authorization: Bearer` header güvenliğiyle 2 adımlı tekli post ve 3 adımlı çoklu Carousel (`2–10` slayt) container polling (`IN_PROGRESS -> FINISHED`) + token yoksa güvenli `DryRunInstagramPublisher`.
  * `EditorialPublishingUseCase`, `SqlAlchemyPostRepository`, FastAPI `/media` statik medya sunumu + `/api/v1/publishing/policy` ucu ve 15 dakikada bir onaylı sırayı kotaya göre boşaltan `newsroom.publish_scheduled_posts` Celery görevi.

### 📊 Faz 6: Veri Analizi Paneli (Streamlit BI) & Portfolyo Vitrinleme
* [ ] **Instagram Insights Toplayıcı:** Paylaşılan postların 24 saat ve 7 gün sonraki izlenme, erişim, kaydetme ve paylaşım metriklerini çeken görev.
* [ ] **Streamlit Analytics Dashboard:**
  * **Şahinbey Olay Isı Haritası:** NER ile çıkarılan mahalle verilerinin Gaziantep/Şahinbey haritası üzerinde kategori bazlı yoğunluk analizi.
  * **Keşfet & İçerik Analitiği:** Kategori, paylaşım saati, başlık rengi ve şablon tipine göre etkileşim korelasyon analizleri.
* [ ] **CV & GitHub Vitrin Paketi:** Mimari diyagramlar, örnek çıktılar, GIF/video demoları ve mülakatlarda anlatılacak **Architecture Decision Records (ADR)** belgelerinin tamamlanması.
