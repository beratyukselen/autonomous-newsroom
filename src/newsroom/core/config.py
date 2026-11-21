"""Application settings and tenant profile loader."""

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class NeighborhoodConfig(BaseModel):
    """Geographic neighborhood definition within a tenant profile."""

    name: str
    latitude: float
    longitude: float


class CoordinatesConfig(BaseModel):
    """Latitude and longitude pair."""

    latitude: float
    longitude: float


class RegionConfig(BaseModel):
    """Regional hierarchy and coordinates for a tenant profile."""

    country: str
    city: str
    primary_district: str
    secondary_districts: list[str] = Field(default_factory=list)
    center_coordinates: CoordinatesConfig
    neighborhoods: list[NeighborhoodConfig] = Field(default_factory=list)


class DeduplicationConfig(BaseModel):
    """Semantic deduplication thresholds for pgvector."""

    similarity_threshold: float = 0.82
    lookback_hours: int = 24


class TenantProfile(BaseModel):
    """Tenant configuration loaded from configs/profiles/<profile_id>.yaml."""

    profile_id: str
    display_name: str
    instagram_handle: str
    language: str = "tr-TR"
    timezone: str = "Europe/Istanbul"
    region: RegionConfig
    branding: dict[str, Any] = Field(default_factory=dict)
    deduplication: DeduplicationConfig = Field(default_factory=DeduplicationConfig)
    schedules: dict[str, Any] = Field(default_factory=dict)
    sources: list[dict[str, Any]] = Field(default_factory=list)


class Settings(BaseSettings):
    """Environment-driven application configuration."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_env: str = "development"
    app_debug: bool = True
    log_level: str = "INFO"
    active_profile: str = "sahinbey"
    profiles_dir: Path = Path("configs/profiles")

    # API Server
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    # Database (PostgreSQL + pgvector)
    postgres_user: str = "newsroom"
    postgres_password: str = "newsroom_secret"
    postgres_db: str = "newsroom_db"
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    database_url: str = "postgresql+asyncpg://newsroom:newsroom_secret@localhost:5432/newsroom_db"

    # Redis & Celery
    redis_url: str = "redis://localhost:6379/0"
    celery_broker_url: str = "redis://localhost:6379/0"
    celery_result_backend: str = "redis://localhost:6379/1"

    # AI & Embeddings
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.8-flash"
    gemini_image_model: str = "gemini-3.1-flash-image"
    openai_api_key: str = ""
    embedding_dimension: int = 1536

    # Langfuse LLMOps
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "http://localhost:3000"

    # Publishers
    telegram_bot_token: str = ""
    telegram_editor_chat_id: str = ""
    instagram_access_token: str = ""
    instagram_business_account_id: str = ""

    def load_tenant_profile(self, profile_id: str | None = None) -> TenantProfile:
        """Load and validate the active YAML tenant profile."""
        target = profile_id or self.active_profile
        profile_path = self.profiles_dir / f"{target}.yaml"
        if not profile_path.exists():
            msg = f"Tenant profile file not found: {profile_path}"
            raise FileNotFoundError(msg)
        with profile_path.open("r", encoding="utf-8") as fh:
            raw_data: dict[str, Any] = yaml.safe_load(fh)
        return TenantProfile.model_validate(raw_data)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings singleton."""
    return Settings()
