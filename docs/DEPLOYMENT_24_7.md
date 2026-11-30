# 🌐 7/24 Otonom Kurulum Rehberi (Bilgisayar Kapalıyken Çalıştırma)

Bu rehber, **Autonomous Newsroom (`@sahinbeysondakika`)** sistemini kendi Mac bilgisayarın kapalıyken 7/24 kesintisiz çalışacak şekilde tek komutla ayağa kaldırmanı sağlar.

---

## 🏗️ 7/24 Production Stack İçinde Ne Var?
`docker-compose.prod.yml` tek komutla 6 (+1 opsiyonel tünel) servisi `restart: unless-stopped` korumasıyla çalıştırır:

| Servis | Görevi |
|---|---|
| `postgres` | PostgreSQL 16 + `pgvector` (haberler, kümeler, gönderiler — kalıcı volume) |
| `redis` | Celery kuyruk ve sonuç deposu (`appendonly yes`) |
| `api` | FastAPI `/health` + `/media` statik PNG/JPEG sunucusu (açılışta `alembic upgrade head` çalıştırır) |
| `worker` | Celery Worker (8 yerel kaynak kazıma, Gemini embedding/3-Ajan LangGraph, Playwright Chromium `1080×1350` render) |
| `beat` | Celery Beat (`Europe/Istanbul`): her 5 dk haber tarama & dedup, günde **5 AI slot** (`08:30, 12:30, 15:30, 18:30, 20:30`), `08:00` GASKİ su kesintisi, `17:30` Nöbetçi Eczaneler, her 15 dk onaylı sıra yayını |
| `telegram-bot` | `aiogram 3.x` Editör Botu (tek instance — sıfır `TelegramConflictError` çakışması!) |
| `cloudflared` | *(Opsiyonel `--profile tunnel`)* Ücretsiz Cloudflare Named Tunnel ile sunucuda tek port açmadan kalıcı `https://...` medya adresi |

> Tüm rendered görseller ortak `media_output` Docker volume'üne yazılır (`/app/output`); böylece `worker` üretir, `telegram-bot` önizler/yeniler ve `api` `/media/...` altından Meta Instagram Graph API'ye servis eder!

---

## 💻 Sunucu Seçenekleri (En Az 2 vCPU / 4 GB RAM Önerilir)
1. **Linux VPS (Hetzner CX22 / Contabo / DigitalOcean — ~\$4–5/ay):** Limitli sanal kartla sıfır sürpriz fatura, en kararlı kurulum.
2. **Oracle Cloud Always Free (4 ARM OCPU / 24 GB RAM — \$0/ay):** Ömür boyu ücretsiz (kayıtta kart doğrulaması ister).
3. **Evde Eski Laptop / Mini PC / Raspberry Pi (\$0/ay):** Ev Wi-Fi'ında `cloudflared` ile modem port açmadan çalışır.

---

## 🚀 5 Dakikada Kurulum (Ubuntu 24.04)

### 1. Sunucuda Docker Kur
```bash
curl -fsSL https://get.docker.com | sh
sudo usermod -aG docker $USER
newgrp docker
```

### 2. Repoyu Klonla ve `.env` Dosyanı Hazırla
```bash
git clone https://github.com/beratyukselen/autonomous-newsroom.git
cd autonomous-newsroom
cp .env.example .env
nano .env
```

`.env` içinde mutlaka doldurman gerekenler:
- `POSTGRES_PASSWORD=` (güçlü bir parola seç)
- `GEMINI_API_KEY=` (Free Tier Gemini API anahtarın)
- `GEMINI_MODEL=gemini-3.8-flash` ve `GEMINI_FALLBACK_MODELS=gemini-3.5-flash`
- `TELEGRAM_BOT_TOKEN=` ve `TELEGRAM_EDITOR_CHAT_ID=`
- `INSTAGRAM_ACCESS_TOKEN=` (60 günlük Long-Lived Token) ve `INSTAGRAM_BUSINESS_ACCOUNT_ID=17841478215314540`
- `PUBLIC_MEDIA_BASE_URL=https://media.senindomainin.com/media`
- `CLOUDFLARE_TUNNEL_TOKEN=` *(aşağıdaki 3. adımdan alınır)*

### 3. Ücretsiz Kalıcı Cloudflare Tunnel Oluştur (Port Açmadan HTTPS!)
1. [Cloudflare Zero Trust Dashboard](https://one.dash.cloudflare.com/) -> **Networks -> Tunnels -> Create a tunnel -> Cloudflared**.
2. Tünel adını `sahinbey-newsroom` koy -> çıkan `CLOUDFLARE_TUNNEL_TOKEN` değerini `.env` dosyana ekle.
3. **Public Hostname** ekle:
   - Subdomain: `media`, Domain: kendi domainin
   - Service Type: `HTTP`, URL: **`api:8000`**
4. `.env` içindeki `PUBLIC_MEDIA_BASE_URL` satırını `https://media.senindomainin.com/media` yap.

### 4. Tek Komutla 7/24 Başlat!
```bash
# Cloudflare Tunnel dahil tüm 7/24 stack:
docker compose -f docker-compose.prod.yml --profile tunnel up -d --build

# Sağlık & log kontrolü:
docker compose -f docker-compose.prod.yml ps
docker compose -f docker-compose.prod.yml logs -f telegram-bot worker beat
```

### 5. Güncelleme & Bakım
- Yeni kod çekip güncellemek için:
  ```bash
  git pull origin main
  docker compose -f docker-compose.prod.yml --profile tunnel up -d --build
  ```
- **60 Günlük Meta Token Hatırlatması:** Meta Graph API Long-Lived User Token'ı 60 günde bir yenilenir; takvimine 55 günde bir hatırlatma koyup `.env` güncelledikten sonra `docker compose -f docker-compose.prod.yml restart worker telegram-bot` demen yeterlidir.
