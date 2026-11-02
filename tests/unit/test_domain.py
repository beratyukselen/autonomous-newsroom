"""Unit tests for domain entities and enumerations."""

from uuid import uuid4

from newsroom.domain.entities import (
    EventClusterEntity,
    GeneratedPostEntity,
    NewsSourceEntity,
    PostMetricEntity,
    RawArticleEntity,
)
from newsroom.domain.enums import (
    ApprovalStatus,
    ClusterStatus,
    EventCategory,
    SourceType,
    TemplateType,
)


def test_news_source_entity_defaults() -> None:
    source = NewsSourceEntity(
        name="Gaziantep Eczacı Odası",
        source_type=SourceType.SCRAPER,
        base_url="https://www.gaziantepeo.org.tr",
    )
    assert source.trust_score == 80
    assert source.is_active is True
    assert source.source_type == SourceType.SCRAPER


def test_event_cluster_and_article_entities() -> None:
    cluster = EventClusterEntity(
        canonical_title="Karataş Mahallesi'nde Planlı Elektrik Kesintisi",
        category=EventCategory.ELEKTRIK,
        district="Şahinbey",
        neighborhood="Karataş",
        urgency_score=8,
    )
    assert cluster.status == ClusterStatus.NEW
    assert cluster.category == EventCategory.ELEKTRIK

    article = RawArticleEntity(
        source_id=uuid4(),
        cluster_id=cluster.id,
        external_id="edas-2026-11-02-001",
        title="Şahinbey Karataş Kesinti Duyurusu",
        content="Karataş bölgesinde şebeke bakım çalışması yapılacaktır.",
        media_urls=["https://example.com/photo.jpg"],
    )
    assert article.cluster_id == cluster.id
    assert len(article.media_urls) == 1


def test_generated_post_and_metrics_entities() -> None:
    post = GeneratedPostEntity(
        cluster_id=uuid4(),
        template_type=TemplateType.POWER_OUTAGE,
        template_payload={"headline": "ŞAHİNBEY ELEKTRİK KESİNTİSİ"},
        rendered_image_path="output/power_outage_01.png",
        caption="Bugün Şahinbey'de planlı kesinti yaşanacak mahalleler.",
    )
    assert post.approval_status == ApprovalStatus.AUTO_APPROVED

    metric = PostMetricEntity(
        post_id=post.id,
        impressions=12500,
        reach=9800,
        likes=420,
        saves=195,
        shares=310,
        engagement_rate=9.43,
    )
    assert metric.post_id == post.id
    assert metric.saves == 195
