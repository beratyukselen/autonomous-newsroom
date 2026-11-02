# 🚀 Autonomous Newsroom

**Autonomous Multi-Agent Local News Intelligence & Programmatic Media Engine**

Production-grade, configuration-driven media automation engine combining **LangGraph Multi-Agent AI**, **Semantic Deduplication (`pgvector`)**, **Computer Vision (`OpenCV / YOLOv11`)**, **Programmatic Visual Rendering (`Playwright + TailwindCSS`)**, and **Geo-NLP Analytics (`Streamlit BI`)**.

First live tenant profile: **`@sahinbeysondakika`** (Gaziantep / Şahinbey — [`configs/profiles/sahinbey.yaml`](configs/profiles/sahinbey.yaml)).

---

## 🏗️ Architecture & Tech Stack

- **Language & Tooling:** Python 3.12+, `uv`, `ruff`, `mypy --strict`, `pytest`, `pre-commit`
- **Architecture:** Clean / Hexagonal Architecture (`src/newsroom/{core,domain,application,infrastructure,workers,api}`)
- **Backend & Async Queue:** FastAPI, SQLAlchemy 2.0 (Async), Alembic, Celery + Redis
- **Database & Vector Search:** PostgreSQL 16 + `pgvector` (HNSW cosine similarity deduplication)
- **Multi-Agent AI & LLMOps:** LangGraph, PydanticAI, LiteLLM, Langfuse
- **Visual Engine:** Playwright HTML/TailwindCSS `1080x1350` Renderer + OpenCV/YOLO Smart Auto-Crop
- **Distribution & HITL:** Telegram Editor Bot (`aiogram`) + Official Meta Instagram Graph API

Detailed system diagrams, ER schema, and the 6-phase engineering roadmap are documented in [`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md).

---

## ⚡ Quick Start (Phase 0)

```bash
# 1. Install dependencies with uv
make install

# 2. Copy environment configuration
cp .env.example .env

# 3. Start PostgreSQL (pgvector), Redis, and Langfuse
make up

# 4. Run database migrations
make migrate

# 5. Run quality gates (Ruff + Mypy strict + Pytest)
make check

# 6. Start FastAPI development server
make api
```
