# 💸 0 TL / Ay Serverless 7/24 Kurulum Rehberi (Kart Gerektirmez!)

Bu rehber, **Autonomous Newsroom (`@sahinbeysondakika`)** sistemini **kredi kartı vermeden, 0 TL/ay maliyetle** ve **Mac bilgisayarın tamamen kapalıyken 7/24** çalıştırmanı sağlar — üstelik telefonundan **5 interaktif Telegram butonuyla** tam kontrollü!

---

## ⚙️ Nasıl Çalışır?
1. **GitHub Actions Cron (`newsroom-cron.yml` — 0 TL, Sınırsız Dakika):**
   - `08:00` (+ gün içi haber slotlarında kontrol) **GASKİ Su Kesintisi** — aktif kesinti varsa onaysız direkt Instagram'da otomatik paylaşılır ve linki Telegram'a bildirilir (günde en fazla 1 kez, duplicate korumalı).
   - `08:30`, `12:30`, `15:30`, `18:30`, `20:30` **5 Altın AI Haber Slotu** + onaylı sıra yayını (AI haberler 5 butonla Telegram onayına düşer).
   - `17:30` **Şahinbey Nöbetçi Eczaneler** — onaysız direkt Instagram'da otomatik paylaşılır ve canlı linki Telegram'a bildirilir.
   - Üretilen `1080×1350` sRGB JPEG'ler otomatik olarak `serverless-state` dalına yüklenir, GitHub CDN HTTP 200 doğrulaması yapıldıktan sonra Instagram'a veya Telegram onayına iletilir.
2. **Cloudflare Worker Webhook & Dakik Cron Tetikleyici (`cloudflare/telegram_webhook.js` — 0 TL, Kartsız):**
   - Telefonundan **`✅ Hemen Paylaş`**, **`🎨 Görseli Yenile`**, **`✏️ Açıklamayı Düzenle`**, **`⏰ Sıraya Ekle`**, **`❌ Reddet`**, **`/status`** veya anlık haber taraması için **`/haber`** dediğinde 0.1 saniyede yakalayıp GitHub Actions'ı tetikler!
   - GitHub'ın zaman zaman atlayan yerel `schedule` cron'u yerine Cloudflare'ın **saniyesi saniyesine çalışan ücretsiz Cron Trigger** özelliği kullanılır (`Settings -> Trigger events -> Cron Triggers`):
     - `0 5 * * *` *(08:00 TR → GASKİ Su Kesintisi)*
     - `30 5,9,12,15,17 * * *` *(08:30, 12:30, 15:30, 18:30, 20:30 TR → AI Haber Slotu)*
     - `30 14 * * *` *(17:30 TR → Şahinbey Nöbetçi Eczaneler)*
3. **GitHub CDN (`raw.githubusercontent.com` — 0 TL):**
   - Meta Instagram Graph API, `serverless-state` dalındaki JPEG'i ücretsiz HTTPS CDN üzerinden çekip **`@sahinbeysondakika`** hesabında yayınlar ve canlı linki Telegram'ına geri gönderir!

---

## 🛠️ 5 Dakikada Kurulum (3 Kısa Adım)

### Adım 1 — GitHub Secrets Ekle (2 dk)
GitHub'da `beratyukselen/autonomous-newsroom` -> **Settings -> Secrets and variables -> Actions -> New repository secret** kısmına `.env` dosyanındaki şu 5 gizli değeri ekle:
1. `GEMINI_API_KEY`
2. `TELEGRAM_BOT_TOKEN`
3. `TELEGRAM_EDITOR_CHAT_ID`
4. `INSTAGRAM_ACCESS_TOKEN` *(60 günlük Long-Lived Token)*
5. `INSTAGRAM_BUSINESS_ACCOUNT_ID` (`17841478215314540`)

> Bu adımdan hemen sonra **Actions -> `24/7 Serverless Newsroom (0 TL Cron)` -> Run workflow (`pharmacy`)** diyerek ilk 0 TL bulut koşusunu test edebilirsin!

---

### Adım 2 — Ücretsiz Cloudflare Worker Kur (2 dk, Kart İstemez!)
1. [dash.cloudflare.com](https://dash.cloudflare.com/) adresinden ücretsiz hesap aç (**kredi kartı gerekmez!**).
2. Sol menüden **Workers & Pages -> Create -> Create Worker** tıkla (ad: `sahinbey-newsroom-webhook`) -> **Deploy**.
3. **Edit code**'a tıkla, repodaki [cloudflare/telegram_webhook.js](file:///Users/beratyukselen/Desktop/autonomous-newsroom/cloudflare/telegram_webhook.js) içeriğinin tamamını yapıştırıp **Deploy** de.
4. Worker ayarlarında **Settings -> Variables and Secrets** altına şu 5 değişkeni ekle:
   - `TELEGRAM_BOT_TOKEN` *(Secret)* — BotFather token'ın
   - `TELEGRAM_EDITOR_CHAT_ID` *(Text)* — Senin Telegram chat ID numaran
   - `TELEGRAM_WEBHOOK_SECRET` *(Secret)* — Kendi uydurduğun rastgele güçlü bir şifre (ör. `sahinbey_wh_9f3a8c...`)
   - `GITHUB_REPO` *(Text)* — `beratyukselen/autonomous-newsroom`
   - `GITHUB_PAT` *(Secret)* — GitHub -> Settings -> Developer settings -> **Fine-grained personal access tokens** -> yalnızca `autonomous-newsroom` reposuna **`Contents: Read and write`** izniyle üretilen token!

---

### Adım 3 — Telegram Botunu Cloudflare Worker'a Bağla (10 sn!)
Terminalinden (token'ları kendi değerlerinle değiştirerek) şu tek `curl` komutunu çalıştır:

```bash
curl -X POST "https://api.telegram.org/bot<TELEGRAM_BOT_TOKEN>/setWebhook" \
  -H "Content-Type: application/json" \
  -d '{
    "url": "https://sahinbey-newsroom-webhook.<kullanici-adin>.workers.dev",
    "secret_token": "<TELEGRAM_WEBHOOK_SECRET>"
  }'
```

`"ok": true, "description": "Webhook was set"` cevabını aldığında **BİTTİ!!** 🎉
Artık Mac bilgisayarını tamamen kapatabilirsin — sistem **0 TL / ay** maliyetle 7/24 telefonundan yönetilebilir!

> 💡 **Tekrar lokalde `make bot` test etmek istersen:** Webhook'u geçici kaldırmak için `https://api.telegram.org/bot<TOKEN>/deleteWebhook` çağırman yeterlidir.
