# Autonomous Newsroom — Agent Context & Engineering Rules

Bu repo, herhangi bir yerel veya sektörel medya operasyonunu (ilk canlı profil olarak `@sahinbeysondakika` — Gaziantep / Şahinbey) uçtan uca otonomlaştıran; aynı zamanda **AI Engineer / Data Engineer / Backend Engineer** portfolyosu için üretim kalitesinde (production-grade) geliştirilen **Multi-Agent AI News Intelligence & Programmatic Media Engine** projesidir.

## 1. Temel Mimari Hafıza ve Plan
- Projenin tüm mimari diyagramları, veritabanı şeması, teknoloji yığını ve 6 fazlı yol haritası `docs/PROJECT_PLAN.md` dosyasındadır. İşe başlamadan önce `docs/PROJECT_PLAN.md` dosyasını oku.
- Repo ve kod tabanı genel amaçlıdır (`autonomous-newsroom`); `@sahinbeysondakika` (Gaziantep/Şahinbey) ayarları, mahalle listesi, haber kaynakları ve görsel kimlik bilgileri `configs/profiles/sahinbey.yaml` altında bir tenant/profil olarak tutulur.
- Kullanıcının mevcut `@sahinbeysondakika` Instagram sayfasına ait referans ekran görüntüleri `docs/reference_screenshots/` dizinindedir.

## 2. Mühendislik ve Kod Kalitesi Standartları
- **Dil & Paket Yöneticisi:** Python 3.12+ ve `uv`.
- **Mimari:** Clean / Hexagonal Architecture (`src/newsroom/{core,domain,application,infrastructure,workers,api}`).
- **Kalite Kapıları:** `ruff` (lint + format), `mypy` (strict type checking), `pytest` (unit & integration testleri).
- **Git & GitHub Disiplini:**
  - `main` (production) ve `develop` (integration) dalları kullanılır.
  - Özellikler `feat/<faz>-<ozellik>`, düzeltmeler `fix/<hata>`, altyapı işleri `chore/<is>` branch'lerinde geliştirilir.
  - Commit mesajlarında **Conventional Commits** (`feat(renderer): ...`, `chore(setup): ...`) standardına uyulur.
- **Sırlar ve Güvenlik:** API anahtarları, token'lar veya parolalar asla koda veya git geçmişine yazılmaz; `.env` üzerinden `pydantic-settings` ile okunur.
