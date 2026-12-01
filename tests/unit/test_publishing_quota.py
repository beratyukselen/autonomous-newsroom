"""Unit tests for Explore priority scoring and the 5 AI + 1 Pharmacy daily quota engine."""

from newsroom.core.config import PublishingPolicyConfig, Settings
from newsroom.domain.enums import EventCategory
from newsroom.domain.rules import (
    EditorialCandidate,
    compute_explore_score,
    evaluate_daily_quota,
    extract_source_key,
    infer_initial_category,
    infer_initial_urgency,
    rank_top_explore_candidates,
)


def test_explore_score_rewards_corroboration_media_and_neighborhood() -> None:
    strong = EditorialCandidate(
        cluster_id="c1",
        category=EventCategory.TRAFIK,
        urgency_score=8,
        source_count=3,
        has_real_media=True,
        is_primary_district=True,
        has_neighborhood_match=True,
    )
    weak = EditorialCandidate(
        cluster_id="c2",
        category=EventCategory.BELEDIYE,
        urgency_score=5,
        source_count=1,
        has_real_media=False,
        is_primary_district=False,
        has_neighborhood_match=False,
    )

    assert compute_explore_score(strong) == 90.0
    assert compute_explore_score(weak) == 25.0


def test_daily_quota_enforces_five_ai_posts_and_exempts_pharmacy() -> None:
    profile = Settings(active_profile="sahinbey").load_tenant_profile()
    policy = profile.publishing
    assert policy.max_daily_ai_posts == 5
    assert policy.include_daily_pharmacy is True

    # 6th ordinary AI post is blocked when 5/5 AI posts have already published today
    sixth_news = EditorialCandidate(
        cluster_id="news-6",
        category=EventCategory.SPOR,
        urgency_score=7,
        has_real_media=True,
    )
    blocked = evaluate_daily_quota(
        sixth_news,
        published_ai_today=5,
        category_counts_today={EventCategory.ASAYIS: 2, EventCategory.BELEDIYE: 2},
        minutes_since_last_post=180.0,
        policy=policy,
    )
    assert blocked.allowed is False
    assert "kotası doldu" in blocked.reason

    # Fixed daily Nöbetçi Eczane post is still allowed (5 AI + 1 Pharmacy)
    pharmacy = EditorialCandidate(
        cluster_id="pharmacy-1",
        category=EventCategory.ECZANE,
        urgency_score=6,
        is_utility_exempt=True,
    )
    allowed_pharmacy = evaluate_daily_quota(
        pharmacy,
        published_ai_today=5,
        category_counts_today={EventCategory.ASAYIS: 2, EventCategory.BELEDIYE: 2},
        minutes_since_last_post=20.0,
        policy=policy,
    )
    assert allowed_pharmacy.allowed is True
    assert allowed_pharmacy.is_breaking_override is False


def test_breaking_override_bypasses_quota_and_cooldown() -> None:
    policy = PublishingPolicyConfig(max_daily_ai_posts=5, min_gap_minutes=120)
    emergency = EditorialCandidate(
        cluster_id="eq-1",
        category=EventCategory.ASAYIS,
        urgency_score=9,
        source_count=4,
        has_real_media=True,
    )
    decision = evaluate_daily_quota(
        emergency,
        published_ai_today=5,
        category_counts_today={EventCategory.ASAYIS: 2},
        minutes_since_last_post=12.0,
        policy=policy,
    )
    assert decision.allowed is True
    assert decision.is_breaking_override is True
    assert decision.next_slot_label == "ACİL"


def test_category_diversity_and_cooldown_guardrails() -> None:
    policy = PublishingPolicyConfig(
        max_daily_ai_posts=5,
        max_per_category_per_day=2,
        min_gap_minutes=120,
    )
    third_municipality = EditorialCandidate(
        cluster_id="bel-3",
        category=EventCategory.BELEDIYE,
        urgency_score=7,
    )
    div_blocked = evaluate_daily_quota(
        third_municipality,
        published_ai_today=2,
        category_counts_today={EventCategory.BELEDIYE: 2},
        minutes_since_last_post=200.0,
        policy=policy,
    )
    assert div_blocked.allowed is False
    assert "çeşitlilik" in div_blocked.reason

    too_soon = EditorialCandidate(
        cluster_id="trafik-1",
        category=EventCategory.TRAFIK,
        urgency_score=7,
    )
    cooldown_blocked = evaluate_daily_quota(
        too_soon,
        published_ai_today=1,
        category_counts_today={EventCategory.BELEDIYE: 1},
        minutes_since_last_post=45.0,
        policy=policy,
    )
    assert cooldown_blocked.allowed is False
    assert "soğuma" in cooldown_blocked.reason


def test_rank_top_explore_candidates_enforces_diversity_and_min_urgency() -> None:
    candidates = [
        EditorialCandidate("b1", EventCategory.BELEDIYE, urgency_score=8, has_real_media=True),
        EditorialCandidate("b2", EventCategory.BELEDIYE, urgency_score=8, has_real_media=True),
        EditorialCandidate("b3", EventCategory.BELEDIYE, urgency_score=8, has_real_media=True),
        EditorialCandidate("t1", EventCategory.TRAFIK, urgency_score=7, source_count=2),
        EditorialCandidate("s1", EventCategory.SPOR, urgency_score=6, has_real_media=True),
        EditorialCandidate("low", EventCategory.EKONOMI, urgency_score=3, has_real_media=True),
    ]
    ranked = rank_top_explore_candidates(
        candidates,
        max_slots=5,
        max_per_category=2,
        min_urgency=5,
    )
    ids = [cand.cluster_id for cand, _ in ranked]
    assert len(ids) == 4
    assert ids.count("b3") == 0  # 3rd BELEDIYE dropped by diversity cap
    assert "low" not in ids  # urgency < 5 filtered out
    assert "t1" in ids and "s1" in ids


def test_viral_explore_urgency_beats_routine_protocol_pr_and_normalizes_sources() -> None:
    fire_title = "Gaziantep Şahinbey'de restoranda yangın çıktı"
    fire_cat = infer_initial_category(fire_title)
    assert fire_cat == EventCategory.ASAYIS
    assert infer_initial_urgency(fire_cat, fire_title) == 9

    market_title = "Şahinbey'de tarihi geçmiş ürün satan zincir markete kapatma cezası"
    market_cat = infer_initial_category(market_title)
    assert market_cat == EventCategory.ASAYIS
    assert infer_initial_urgency(market_cat, market_title) == 9

    visit_title = "Dünya Üçüncüsü Ampute Milli Takımı'ndan Vali Çeber'e Ziyaret"
    visit_cat = infer_initial_category(visit_title)
    assert infer_initial_urgency(visit_cat, visit_title) == 3

    contest_title = "Umre Ödüllü Kitap Okuma Yarışmasında Yeni Heyecan"
    contest_cat = infer_initial_category(contest_title)
    assert infer_initial_urgency(contest_cat, contest_title) == 3

    impact_title = "Karataş'ta yeni alt geçit ve öğrencilere burs desteği açılıyor"
    impact_cat = infer_initial_category(impact_title)
    assert impact_cat == EventCategory.BELEDIYE
    assert infer_initial_urgency(impact_cat, impact_title) == 6

    assert (
        extract_source_key(url="https://www.sahinbey.bel.tr/haber/1/11072/x.aspx")
        == "sahinbey.bel.tr"
    )
    assert (
        extract_source_key(url="https://yerel-haberler.haberturk.com/gaziantep-haberleri/x")
        == "haberturk.com"
    )
    assert (
        extract_source_key(url="https://www.dha.com.tr/yerel-haberler/gaziantep/x") == "dha.com.tr"
    )
