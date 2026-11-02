"""Unit tests for FastAPI health and tenant profile endpoints."""

from httpx import ASGITransport, AsyncClient

from newsroom.api.main import app


async def test_health_endpoint() -> None:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["service"] == "autonomous-newsroom"
    assert payload["active_profile"] == "sahinbey"


async def test_active_profile_endpoint() -> None:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/api/v1/profile")

    assert response.status_code == 200
    payload = response.json()
    assert payload["profile_id"] == "sahinbey"
    assert payload["instagram_handle"] == "@sahinbeysondakika"
    assert payload["city"] == "Gaziantep"
    assert payload["primary_district"] == "Şahinbey"
    assert payload["neighborhood_count"] >= 15
