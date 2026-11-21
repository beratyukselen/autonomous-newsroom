"""Health check and tenant profile inspection endpoints."""

from fastapi import APIRouter
from pydantic import BaseModel

from newsroom import __version__
from newsroom.core.config import PublishingPolicyConfig, get_settings

router = APIRouter(tags=["System"])


class HealthResponse(BaseModel):
    """Health check response payload."""

    status: str
    service: str
    version: str
    environment: str
    active_profile: str


class ProfileSummaryResponse(BaseModel):
    """Summary of the active tenant profile."""

    profile_id: str
    display_name: str
    instagram_handle: str
    city: str
    primary_district: str
    neighborhood_count: int
    source_count: int


@router.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Return service liveness and active profile status."""
    settings = get_settings()
    return HealthResponse(
        status="ok",
        service="autonomous-newsroom",
        version=__version__,
        environment=settings.app_env,
        active_profile=settings.active_profile,
    )


@router.get("/api/v1/profile", response_model=ProfileSummaryResponse)
async def get_active_profile() -> ProfileSummaryResponse:
    """Return metadata for the currently active tenant profile."""
    settings = get_settings()
    profile = settings.load_tenant_profile()
    return ProfileSummaryResponse(
        profile_id=profile.profile_id,
        display_name=profile.display_name,
        instagram_handle=profile.instagram_handle,
        city=profile.region.city,
        primary_district=profile.region.primary_district,
        neighborhood_count=len(profile.region.neighborhoods),
        source_count=len(profile.sources),
    )


@router.get("/api/v1/publishing/policy", response_model=PublishingPolicyConfig)
async def get_publishing_policy() -> PublishingPolicyConfig:
    """Return active daily quota, cooldown, and Explore cadence rules."""
    settings = get_settings()
    profile = settings.load_tenant_profile()
    return profile.publishing
