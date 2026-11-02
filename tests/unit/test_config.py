"""Unit tests for application settings and tenant profile loading."""

from pathlib import Path

import pytest

from newsroom.core.config import Settings


def test_load_sahinbey_tenant_profile() -> None:
    settings = Settings(active_profile="sahinbey", profiles_dir=Path("configs/profiles"))
    profile = settings.load_tenant_profile()

    assert profile.profile_id == "sahinbey"
    assert profile.instagram_handle == "@sahinbeysondakika"
    assert profile.region.city == "Gaziantep"
    assert profile.region.primary_district == "Şahinbey"
    assert len(profile.region.neighborhoods) >= 15
    assert profile.deduplication.similarity_threshold == 0.82
    assert len(profile.sources) >= 4


def test_load_missing_tenant_profile_raises() -> None:
    settings = Settings(active_profile="nonexistent", profiles_dir=Path("configs/profiles"))
    with pytest.raises(FileNotFoundError):
        settings.load_tenant_profile()
