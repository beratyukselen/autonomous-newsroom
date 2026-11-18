"""Fail-open Langfuse v2 LLMOps tracer for agent latency and token observability."""

import base64
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import httpx
import structlog

from newsroom.core.config import Settings

logger = structlog.get_logger(__name__)


@dataclass(frozen=True, slots=True)
class TracedSpan:
    """In-memory snapshot of an observed LLM agent call."""

    trace_id: str
    agent_name: str
    model_name: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    recorded_at: datetime = field(default_factory=lambda: datetime.now(UTC))


class LangfuseHttpTracer:
    """Records multi-agent traces to self-hosted/cloud Langfuse with fail-open safety."""

    def __init__(
        self,
        host: str = "http://localhost:3000",
        public_key: str = "",
        secret_key: str = "",
        timeout_seconds: float = 4.0,
    ) -> None:
        self.host = host.rstrip("/")
        self.public_key = public_key.strip()
        self.secret_key = secret_key.strip()
        self.timeout_seconds = timeout_seconds
        self.recorded_spans: list[TracedSpan] = []

    @property
    def is_remote_enabled(self) -> bool:
        """True only when real Langfuse API keys (not default placeholders) are configured."""
        return (
            bool(self.public_key)
            and bool(self.secret_key)
            and self.public_key != "pk-lf-local"
            and self.secret_key != "sk-lf-local"
        )

    def start_trace(self, name: str, metadata: dict[str, Any] | None = None) -> str:
        """Generate a unique trace ID and log workflow start."""
        trace_id = str(uuid4())
        logger.info("llmops.trace_started", trace_id=trace_id, name=name, metadata=metadata or {})
        return trace_id

    async def record_generation(
        self,
        trace_id: str,
        agent_name: str,
        model_name: str,
        input_preview: str,
        output_preview: str,
        prompt_tokens: int,
        completion_tokens: int,
        latency_ms: float,
    ) -> None:
        """Store span locally, log via structlog, and push to Langfuse if enabled."""
        span = TracedSpan(
            trace_id=trace_id,
            agent_name=agent_name,
            model_name=model_name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=round(latency_ms, 2),
        )
        self.recorded_spans.append(span)

        logger.info(
            "llmops.agent_generation",
            trace_id=trace_id,
            agent=agent_name,
            model=model_name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=round(latency_ms, 2),
        )

        if not self.is_remote_enabled:
            return

        now_iso = datetime.now(UTC).isoformat()
        auth_token = base64.b64encode(f"{self.public_key}:{self.secret_key}".encode()).decode(
            "ascii"
        )
        batch_payload = {
            "batch": [
                {
                    "id": str(uuid4()),
                    "timestamp": now_iso,
                    "type": "generation-create",
                    "body": {
                        "id": str(uuid4()),
                        "traceId": trace_id,
                        "name": agent_name,
                        "model": model_name,
                        "input": input_preview[:800],
                        "output": output_preview[:800],
                        "usage": {
                            "input": prompt_tokens,
                            "output": completion_tokens,
                            "total": prompt_tokens + completion_tokens,
                        },
                        "metadata": {"latency_ms": round(latency_ms, 2)},
                    },
                }
            ]
        }

        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                await client.post(
                    f"{self.host}/api/public/ingestion",
                    headers={"Authorization": f"Basic {auth_token}"},
                    json=batch_payload,
                )
        except httpx.HTTPError as exc:
            # Fail-open: observability outage must never halt news publishing!
            logger.warning("llmops.langfuse_push_failed", error=str(exc))


def create_llmops_tracer(settings: Settings) -> LangfuseHttpTracer:
    """Create a LangfuseHttpTracer from environment settings."""
    return LangfuseHttpTracer(
        host=settings.langfuse_host,
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key,
    )
