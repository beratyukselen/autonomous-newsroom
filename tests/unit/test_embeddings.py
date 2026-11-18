"""Unit tests for embedding providers, cosine math, and provider factory selection."""

import math

import pytest

from newsroom.core.config import Settings
from newsroom.infrastructure.ai import (
    GeminiEmbeddingProvider,
    LocalHashEmbeddingProvider,
    OpenAIEmbeddingProvider,
    cosine_similarity,
    create_embedding_provider,
    prepare_article_embedding_text,
)


def test_cosine_similarity_identities_and_edge_cases() -> None:
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert cosine_similarity([0.0, 0.0], [1.0, 2.0]) == 0.0

    with pytest.raises(ValueError, match="dimension mismatch"):
        cosine_similarity([1.0], [1.0, 2.0])


async def test_local_hash_embedder_produces_unit_vectors_and_separates_topics() -> None:
    embedder = LocalHashEmbeddingProvider(dimension=1536)

    v_fire_1 = await embedder.embed_text(
        "Şahinbey Karataş Mahallesi'nde fabrika yangını çıktı, itfaiye ekipleri müdahale etti."
    )
    v_fire_2 = await embedder.embed_text(
        "Karataş'ta fabrika yangını! Gaziantep itfaiye ekipleri alevlere müdahale ediyor."
    )
    v_sports = await embedder.embed_text(
        "Gaziantep FK deplasmanda galibiyet hedefliyor, antrenman tamamlandı."
    )

    assert len(v_fire_1) == 1536
    assert math.sqrt(sum(x * x for x in v_fire_1)) == pytest.approx(1.0, abs=1e-5)

    sim_same_event = cosine_similarity(v_fire_1, v_fire_2)
    sim_diff_event = cosine_similarity(v_fire_1, v_sports)
    assert sim_same_event > sim_diff_event + 0.30
    assert sim_same_event > 0.55
    assert sim_diff_event < 0.25


def test_embedding_provider_factory_picks_configured_key() -> None:
    local_settings = Settings(
        gemini_api_key="your_gemini_api_key_here",
        openai_api_key="",
    )
    assert isinstance(create_embedding_provider(local_settings), LocalHashEmbeddingProvider)

    gemini_settings = Settings(gemini_api_key="AIzaSyRealKey123", openai_api_key="")
    assert isinstance(create_embedding_provider(gemini_settings), GeminiEmbeddingProvider)

    openai_settings = Settings(gemini_api_key="", openai_api_key="sk-real-key-123")
    assert isinstance(create_embedding_provider(openai_settings), OpenAIEmbeddingProvider)


def test_prepare_article_embedding_text_deduplicates_identical_title_and_body() -> None:
    assert prepare_article_embedding_text("Başlık", "Başlık") == "Başlık"
    combined = prepare_article_embedding_text("Başlık", "Detaylı içerik metni")
    assert combined == "Başlık\nDetaylı içerik metni"
