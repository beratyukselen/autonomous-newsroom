"""End-to-end Editorial Production Use Case bridging LangGraph Agents to Playwright Renderer."""

from dataclasses import dataclass, field
from pathlib import Path

from newsroom.application.dto.agent_outputs import (
    EditorialClassification,
    FactCheckSynthesis,
    _tr_upper,
    sanitize_card_payload_for_instagram,
)
from newsroom.application.dto.visual_cards import BaseCardPayload
from newsroom.core.config import TenantProfile
from newsroom.domain.content_safety import (
    evaluate_content_safety,
    sanitize_caption_for_instagram,
)
from newsroom.domain.entities import EventClusterEntity, RawArticleEntity
from newsroom.domain.interfaces import CardRendererPort
from newsroom.domain.rules import (
    append_source_attribution,
    extract_source_labels,
    is_agency_protected_media,
    is_placeholder_or_logo_media,
)
from newsroom.infrastructure.ai.newsroom_graph import NewsroomMultiAgentGraph
from newsroom.infrastructure.vision.photo_auditor import NewsPhotoAuditorPort


@dataclass(frozen=True, slots=True)
class ProducedPostPackage:
    """Complete editorial package ready for Phase 5 Telegram HITL review & Instagram publishing."""

    cluster_id: str
    trace_id: str
    should_publish: bool
    executed_nodes: list[str]
    skip_reason: str | None = None
    fact_check: FactCheckSynthesis | None = None
    classification: EditorialClassification | None = None
    card_payload: BaseCardPayload | None = None
    rendered_paths: list[Path] = field(default_factory=list)
    caption: str = ""
    safety_notes: list[str] = field(default_factory=list)


class ProducePostFromClusterUseCase:
    """Runs LangGraph 3-Agent pipeline on an EventCluster and renders 1080x1350 PNG card(s)."""

    def __init__(
        self,
        graph: NewsroomMultiAgentGraph,
        renderer: CardRendererPort,
        *,
        photo_auditor: NewsPhotoAuditorPort | None = None,
    ) -> None:
        self.graph = graph
        self.renderer = renderer
        self.photo_auditor = photo_auditor

    async def execute(
        self,
        profile: TenantProfile,
        cluster: EventClusterEntity,
        source_articles: list[RawArticleEntity],
        output_dir: Path = Path("output/generated"),
    ) -> ProducedPostPackage:
        """Synthesize multi-source cluster via LangGraph and render ready-to-approve visual(s)."""
        source_texts = [f"{a.title}. {a.content}".strip() for a in source_articles] or [
            cluster.canonical_title
        ]

        # Pre-LLM Zero-Tolerance Meta Safety Gate (drop suicide/CSAM/gore immediately)
        pre_safety = evaluate_content_safety("\n".join([cluster.canonical_title, *source_texts]))
        if pre_safety.is_blocked:
            return ProducedPostPackage(
                cluster_id=str(cluster.id),
                trace_id="pre-safety-block",
                should_publish=False,
                executed_nodes=["meta_safety_pre_filter"],
                skip_reason=(
                    f"Blocked by Meta safety policy ({','.join(pre_safety.categories)}): "
                    f"{pre_safety.reason}"
                ),
            )

        media_urls: list[str] = []
        for article in source_articles:
            article_text = f"{article.title} {article.content}"
            for url in article.media_urls:
                if not url or url in media_urls:
                    continue
                if is_placeholder_or_logo_media(url):
                    continue
                if is_agency_protected_media(
                    url,
                    source_name=article.source_name or "",
                    article_text=article_text,
                ):
                    continue
                if (
                    self.photo_auditor is not None
                    and not await self.photo_auditor.is_clean_editorial_photo(
                        url, headline=cluster.canonical_title
                    )
                ):
                    continue
                media_urls.append(url)
                if len(media_urls) >= 2:
                    break
            if len(media_urls) >= 2:
                break

        state = await self.graph.run(
            cluster_id=str(cluster.id),
            canonical_title=cluster.canonical_title,
            source_texts=source_texts,
            district=cluster.district,
            neighborhood=cluster.neighborhood,
            source_media_urls=media_urls,
            output_dir=output_dir / "backgrounds",
        )

        if not state.get("should_publish", False):
            return ProducedPostPackage(
                cluster_id=str(cluster.id),
                trace_id=state["trace_id"],
                should_publish=False,
                executed_nodes=list(state.get("executed_nodes", [])),
                skip_reason=state.get("skip_reason"),
                fact_check=state.get("fact_check"),
                classification=state.get("classification"),
            )

        classification = state["classification"]
        art_direction = state["art_direction"]
        raw_card_payload = art_direction.to_card_payload(
            classification=classification,
            background_image=state.get("selected_background", ""),
            brand_name=_tr_upper(profile.display_name),
            instagram_handle=profile.instagram_handle,
        )
        card_payload, card_sanitizations = sanitize_card_payload_for_instagram(raw_card_payload)

        prefix = f"{profile.profile_id}_{str(cluster.id)[:8]}"
        rendered_paths = await self.renderer.render_card(
            payload=card_payload,
            output_dir=output_dir,
            filename_prefix=prefix,
        )

        source_labels = extract_source_labels(
            [
                (
                    a.source_name,
                    a.url
                    or (
                        a.external_id if a.external_id.startswith(("http://", "https://")) else None
                    ),
                    a.title,
                )
                for a in source_articles
            ]
        )
        raw_caption = append_source_attribution(
            art_direction.full_caption_with_hashtags(),
            source_labels,
        )
        sanitized_caption = sanitize_caption_for_instagram(raw_caption)
        safety_notes = list(dict.fromkeys([*card_sanitizations, *sanitized_caption.replacements]))

        return ProducedPostPackage(
            cluster_id=str(cluster.id),
            trace_id=state["trace_id"],
            should_publish=True,
            executed_nodes=list(state.get("executed_nodes", [])),
            fact_check=state.get("fact_check"),
            classification=classification,
            card_payload=card_payload,
            rendered_paths=rendered_paths,
            caption=sanitized_caption.text,
            safety_notes=safety_notes,
        )
