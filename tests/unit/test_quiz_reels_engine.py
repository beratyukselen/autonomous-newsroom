"""Unit tests for the 9:16 Gaziantep/Şahinbey Kinetic-Typography Quiz Reels Engine."""

from __future__ import annotations

import base64
import json
import os
import shutil
import wave
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

import cv2
import httpx
import numpy as np
import pytest
from PIL import Image
from pydantic import BaseModel

from newsroom.application.dto.visual_cards import QuizQuestionItem
from newsroom.application.use_cases.publishing import EditorialPublishingUseCase
from newsroom.core.config import Settings
from newsroom.domain.enums import ApprovalStatus, EventCategory, TemplateType
from newsroom.domain.interfaces.ai import LLMCallResult
from newsroom.domain.interfaces.publishers import EditorialReviewRequest
from newsroom.infrastructure.ai.quiz_generator import (
    QUIZ_TOPICS,
    GaziantepQuizGenerator,
    resolve_quiz_topic,
)
from newsroom.infrastructure.db.json_state_repository import JsonFilePostRepository
from newsroom.infrastructure.db.post_repository import InMemoryPostRepository
from newsroom.infrastructure.publishers.git_cdn import wait_for_cdn_urls
from newsroom.infrastructure.publishers.instagram import (
    DryRunInstagramPublisher,
    MetaInstagramGraphPublisher,
)
from newsroom.infrastructure.publishers.telegram_bot import (
    DryRunTelegramNotifier,
    TelegramEditorNotifier,
    format_review_message,
)
from newsroom.infrastructure.renderer.quiz_reel_renderer import (
    AUDIO_SAMPLE_RATE,
    INTRO_DURATION,
    OUTRO_DURATION,
    QUESTION_DURATION,
    REEL_HEIGHT,
    REEL_WIDTH,
    VOICED_COUNTDOWN_DURATION,
    QuizReelVideoRenderer,
    build_quiz_timeline,
    synthesize_quiz_audio_wav,
)
from newsroom.infrastructure.renderer.quiz_tts import (
    VOICE_SAMPLE_RATE,
    QuizVoiceoverTrack,
    TurkishQuizVoiceoverSynthesizer,
    VoiceClip,
    polish_voice_pcm,
    split_batched_voice_pcm,
)


def _write_tiny_jpg(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.zeros((40, 32, 3), dtype=np.uint8)
    img[:, :] = (40, 30, 150)
    ok, encoded = cv2.imencode(".jpg", img)
    assert ok
    path.write_bytes(encoded.tobytes())
    return path


class _StubStoryRenderer:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def render_story_reshare(
        self,
        *,
        post_image: Path | str,
        output_path: Path,
        instagram_handle: str,
        brand_name: str,
        location_badge: str | None = None,
        slide_count: int = 1,
        logo_path: str = "assets/logo.jpg",
        cta_primary: str | None = None,
        cta_secondary: str | None = None,
        footer_chip: str | None = None,
    ) -> Path:
        self.calls.append(
            {
                "post_image": str(post_image),
                "output_path": str(output_path),
                "cta_primary": cta_primary,
                "cta_secondary": cta_secondary,
                "footer_chip": footer_chip,
                "slide_count": slide_count,
            }
        )
        return _write_tiny_jpg(output_path.with_suffix(".png"))


class _StubQuizLLM:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    async def generate_structured[T: BaseModel](
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
    ) -> LLMCallResult[T]:
        self.prompts.append(user_prompt)
        items = [
            {
                "question": f"Gaziantep test sorusu {i} nedir?",
                "answer": f"Cevap {i}",
            }
            for i in range(1, 11)
        ]
        parsed = response_model.model_validate({"questions": items})
        return LLMCallResult(parsed=parsed, model_name="stub-gemini")


def test_quiz_question_turkish_clue_letter() -> None:
    assert QuizQuestionItem(question="Soru bir nedir?", answer="şahinbey").clue_letter == "Ş"
    assert QuizQuestionItem(question="Soru iki nedir?", answer="ibrahim").clue_letter == "İ"
    assert QuizQuestionItem(question="Soru üç nedir?", answer="ıspanak").clue_letter == "I"
    assert QuizQuestionItem(question="Soru dört nedir?", answer="çay").clue_letter == "Ç"
    assert QuizQuestionItem(question="Soru beş nedir?", answer="27").clue_letter == "2"


def test_resolve_quiz_topic_aliases_and_rotation() -> None:
    assert resolve_quiz_topic("şive") == "sive"
    assert resolve_quiz_topic("YEMEK") == "yemek"
    assert resolve_quiz_topic("gaziantep fk") == "spor"
    assert resolve_quiz_topic("genel") == "gaziantep"
    assert resolve_quiz_topic("şahinbey") == "sahinbey"

    # Rotation skips recently used topics
    rotated = resolve_quiz_topic(None, recent_topics=["sahinbey", "sive", "yemek"])
    assert rotated in QUIZ_TOPICS
    assert rotated not in {"sahinbey", "sive", "yemek"}


@pytest.mark.asyncio
async def test_quiz_generator_llm_and_fallback() -> None:
    profile = Settings().load_tenant_profile()

    # Offline fallback produces 10 verified questions & CTA caption
    fallback_gen = GaziantepQuizGenerator(llm_client=None)
    script = await fallback_gen.generate(profile, topic_key="sive")
    assert script.topic_key == "sive"
    assert len(script.questions) == 10
    assert "Sen kaçını bildin?" in script.caption
    assert "@sahinbeysondakika" in script.caption

    # LLM path forwards avoid_answers to avoid repeating questions
    stub_llm = _StubQuizLLM()
    llm_gen = GaziantepQuizGenerator(llm_client=stub_llm)
    llm_script = await llm_gen.generate(
        profile,
        topic_key="yemek",
        avoid_answers=["Baklava", "Beyran"],
    )
    assert llm_script.topic_key == "yemek"
    assert len(llm_script.questions) == 10
    assert llm_script.questions[0].answer == "Cevap 1"
    assert "Baklava" in stub_llm.prompts[0]
    assert "Beyran" in stub_llm.prompts[0]


def test_synthesize_quiz_audio_wav_produces_48khz_stereo(tmp_path: Path) -> None:
    wav_path = tmp_path / "quiz_audio.wav"
    total_dur = INTRO_DURATION + 3 * QUESTION_DURATION + OUTRO_DURATION
    synthesize_quiz_audio_wav(wav_path, num_questions=3, total_duration=total_dur)

    assert wav_path.exists()
    with wave.open(str(wav_path), "rb") as wf:
        assert wf.getnchannels() == 2
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == AUDIO_SAMPLE_RATE
        frames = wf.readframes(wf.getnframes())
    pcm = np.frombuffer(frames, dtype=np.int16)
    assert pcm.size > AUDIO_SAMPLE_RATE * 2
    assert int(np.max(np.abs(pcm))) > 500


@pytest.mark.asyncio
async def test_quiz_reel_renderer_frames_and_mp4(tmp_path: Path) -> None:
    profile = Settings().load_tenant_profile()
    script = await GaziantepQuizGenerator(llm_client=None).generate(profile, topic_key="sahinbey")
    renderer = QuizReelVideoRenderer(fps=2)

    for ts in (1.2, 4.4, 5.8, INTRO_DURATION + 10 * QUESTION_DURATION + 1.0):
        frame = renderer.render_frame(script, ts)
        assert frame.size == (REEL_WIDTH, REEL_HEIGHT)
        assert frame.mode == "RGB"

    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg binary not installed in environment")

    out_mp4 = tmp_path / "test_quiz.mp4"
    rendered = renderer.render_reel(script, out_mp4)
    assert rendered.video_path.exists()
    assert rendered.video_path.stat().st_size > 10_000
    assert rendered.cover_jpg_path.exists()
    with Image.open(rendered.cover_jpg_path) as cover:
        assert cover.size == (1080, 1350)


@pytest.mark.asyncio
async def test_meta_instagram_publisher_publish_reel() -> None:
    calls: list[tuple[str, str, dict[str, Any] | None]] = []
    poll_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal poll_count
        body = json.loads(request.content.decode("utf-8")) if request.content else None
        calls.append((request.method, request.url.path, body))

        if request.method == "POST" and request.url.path.endswith("/media"):
            return httpx.Response(200, json={"id": "reel_container_42"})
        if request.method == "GET" and request.url.path.endswith("/reel_container_42"):
            poll_count += 1
            status = "IN_PROGRESS" if poll_count == 1 else "FINISHED"
            return httpx.Response(200, json={"status_code": status})
        if request.method == "POST" and request.url.path.endswith("/media_publish"):
            return httpx.Response(200, json={"id": "reel_media_99"})
        if request.method == "GET" and request.url.path.endswith("/reel_media_99"):
            return httpx.Response(200, json={"permalink": "https://www.instagram.com/reel/XYZ/"})
        return httpx.Response(404, json={"error": "unexpected"})

    publisher = MetaInstagramGraphPublisher(
        access_token="live_token_123",
        business_account_id="178414000",
        poll_interval_seconds=0.0,
        transport=httpx.MockTransport(handler),
    )
    res = await publisher.publish_reel(
        "https://cdn.example.com/media/quiz.mp4",
        "10 Soruda Şahinbey!",
        share_to_feed=True,
        thumb_offset_ms=1200,
    )
    assert res.media_id == "reel_media_99"
    assert res.permalink == "https://www.instagram.com/reel/XYZ/"
    assert res.dry_run is False
    assert poll_count == 2
    create_payload = calls[0][2]
    assert create_payload is not None
    assert create_payload["media_type"] == "REELS"
    assert create_payload["video_url"] == "https://cdn.example.com/media/quiz.mp4"
    assert create_payload["share_to_feed"] is True
    assert create_payload["thumb_offset"] == 1200


@pytest.mark.asyncio
async def test_wait_for_cdn_urls_accepts_video_mp4() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith(".mp4"):
            return httpx.Response(200, headers={"content-type": "video/mp4"})
        return httpx.Response(200, headers={"content-type": "image/jpeg"})

    await wait_for_cdn_urls(
        [
            "https://raw.githubusercontent.com/u/r/serverless-state/media/quiz.mp4",
            "https://raw.githubusercontent.com/u/r/serverless-state/media/quiz_cover.jpg",
        ],
        poll_attempts=2,
        poll_interval_seconds=0.0,
        transport=httpx.MockTransport(handler),
    )


@pytest.mark.asyncio
async def test_editorial_workflow_reel_publish_story_and_regen(tmp_path: Path) -> None:
    profile = Settings().load_tenant_profile()
    repo = InMemoryPostRepository()
    reviewer = DryRunTelegramNotifier()
    publisher = DryRunInstagramPublisher()
    story_renderer = _StubStoryRenderer()

    cover_jpg = _write_tiny_jpg(tmp_path / "quiz_cover.jpg")
    video_mp4 = tmp_path / "quiz.mp4"
    video_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42")

    workflow = EditorialPublishingUseCase(
        profile=profile,
        repository=repo,
        reviewer=reviewer,
        publisher=publisher,
        public_media_base_url="https://raw.githubusercontent.com/u/r/serverless-state/media",
        story_renderer=story_renderer,
        regen_output_dir=tmp_path,
    )

    outcome = await workflow.submit_post(
        cluster_id=uuid4(),
        title="🎬 ŞAHİNBEY SORU-CEVAP",
        category=EventCategory.BELEDIYE,
        template_type=TemplateType.VIRAL_CAROUSEL,
        rendered_paths=[cover_jpg],
        video_path=video_mp4,
        caption="Sen kaçını bildin?",
        urgency_score=8,
    )
    assert outcome.approval_status == ApprovalStatus.PENDING
    assert len(reviewer.sent_requests) == 1
    assert reviewer.sent_requests[0].video_path == video_mp4

    # Regen on a Reel returns helpful /quiz hint rather than crashing
    regen_reply = await workflow.handle_editor_action(outcome.post_id, "regen")
    assert "/quiz" in regen_reply

    # publish_story publishes Reel AND 9:16 Story using 4:5 cover JPEG + tailored Reels CTA
    story_reply = await workflow.handle_editor_action(outcome.post_id, "publish_story")
    assert "Gönderi + Hikaye Yayınlandı" in story_reply
    assert len(publisher.published_history) == 2
    assert publisher.published_history[0]["is_reel"] is True
    assert publisher.published_history[0]["video_url"].endswith("/quiz.mp4")
    assert publisher.published_history[1]["is_story"] is True
    assert story_renderer.calls[0]["post_image"] == str(cover_jpg)
    assert story_renderer.calls[0]["cta_primary"] == "YENİ REELS • 10 SORUDA TEST"
    assert story_renderer.calls[0]["footer_chip"] == "GAZİANTEP QUİZ"


@pytest.mark.asyncio
async def test_json_repo_quiz_history_quota_exemption_and_mp4_pruning(tmp_path: Path) -> None:
    media_dir = tmp_path / "media"
    media_dir.mkdir(parents=True, exist_ok=True)
    repo = JsonFilePostRepository(tmp_path / "state.json")

    repo.record_quiz_history("sahinbey", ["Şahinbey", "Zeugma"])
    repo.record_quiz_history("sive", ["Hımm", "Şahinbey"])
    topics, answers = repo.get_quiz_history()
    assert topics == ["sive", "sahinbey"]
    assert answers == ["Hımm", "Şahinbey", "Zeugma"]

    # Active MP4 + expired orphan MP4 pruning check
    active_mp4 = media_dir / "active_quiz.mp4"
    active_cover = media_dir / "active_quiz_cover.jpg"
    stale_mp4 = media_dir / "stale_quiz.mp4"
    active_mp4.write_bytes(b"active")
    active_cover.write_bytes(b"cover")
    stale_mp4.write_bytes(b"stale")
    old_ts = (datetime.now(UTC) - timedelta(days=20)).timestamp()
    os.utime(stale_mp4, (old_ts, old_ts))

    profile = Settings().load_tenant_profile()
    wf = EditorialPublishingUseCase(
        profile=profile,
        repository=repo,
        reviewer=DryRunTelegramNotifier(),
        publisher=DryRunInstagramPublisher(),
        regen_output_dir=media_dir,
    )
    out = await wf.submit_post(
        cluster_id=uuid4(),
        title="Quiz",
        category=EventCategory.BELEDIYE,
        template_type=TemplateType.VIRAL_CAROUSEL,
        rendered_paths=[active_cover],
        video_path=active_mp4,
        caption="Test",
        urgency_score=8,
    )
    await wf.handle_editor_action(out.post_id, "publish")

    # Quiz Reels do not consume daily AI news quota
    stats = await repo.get_today_publish_stats(
        since_utc=datetime.now(UTC) - timedelta(hours=1),
    )
    assert stats.published_ai_today == 0

    repo.prune_old_records(keep_days=14, media_dir=media_dir)
    assert active_mp4.exists()
    assert active_cover.exists()
    assert not stale_mp4.exists()


@pytest.mark.asyncio
async def test_telegram_notifier_sends_video_for_reel_review(tmp_path: Path) -> None:
    video_mp4 = tmp_path / "sample.mp4"
    video_mp4.write_bytes(b"fake_mp4")
    cover_jpg = _write_tiny_jpg(tmp_path / "sample_cover.jpg")

    req = EditorialReviewRequest(
        post_id=uuid4(),
        title="ŞAHİNBEY SORU-CEVAP",
        category=EventCategory.BELEDIYE,
        district="Şahinbey",
        neighborhood=None,
        urgency_score=8,
        explore_score=82.5,
        template_type=TemplateType.VIRAL_CAROUSEL,
        image_paths=[cover_jpg],
        caption="Sen kaçını bildin?",
        video_path=video_mp4,
    )
    msg_html = format_review_message(req)
    assert "YENİ REELS VİDEOSU" in msg_html
    assert "9:16 Reels Video" in msg_html

    events: list[tuple[str, dict[str, Any]]] = []

    class _FakeSession:
        async def close(self) -> None:
            return None

    class _FakeMsg:
        def __init__(self, mid: int) -> None:
            self.message_id = mid

    class _FakeBot:
        session = _FakeSession()

        async def send_video(self, **kwargs: Any) -> _FakeMsg:
            events.append(("send_video", kwargs))
            return _FakeMsg(101)

        async def send_message(self, **kwargs: Any) -> _FakeMsg:
            events.append(("send_message", kwargs))
            return _FakeMsg(102)

    notifier = TelegramEditorNotifier(
        bot_token="123:ABC",
        editor_chat_id="-100123",
        bot_factory=lambda _tok: _FakeBot(),  # type: ignore[arg-type, return-value]
    )
    msg_id = await notifier.send_for_approval(req)
    assert msg_id == "102"
    assert [name for name, _ in events] == ["send_video", "send_message"]
    assert events[0][1]["width"] == 1080
    assert events[0][1]["height"] == 1920
    assert events[0][1]["supports_streaming"] is True


def _make_synthetic_batched_pcm(
    durations: list[float],
    *,
    sample_rate: int = 24_000,
    gap_sec: float = 1.8,
) -> bytes:
    """Create 16-bit PCM containing speech-like tone bursts separated by long silences."""
    parts: list[np.ndarray] = []
    gap = np.zeros(int(gap_sec * sample_rate), dtype=np.float32)
    for idx, dur in enumerate(durations):
        t = np.arange(int(dur * sample_rate), dtype=np.float32) / sample_rate
        tone = 0.35 * np.sin(2.0 * np.pi * (240.0 + idx * 35.0) * t)
        parts.append(tone)
        if idx < len(durations) - 1:
            parts.append(gap)
    full = np.concatenate(parts)
    return np.clip(full * 32767.0, -32767, 32767).astype(np.int16).tobytes()


def test_split_batched_voice_pcm_exact_boundaries() -> None:
    raw_i16 = _make_synthetic_batched_pcm(
        [1.2, 0.7, 1.5],
        sample_rate=VOICE_SAMPLE_RATE,
        gap_sec=1.6,
    )
    pcm_f32 = np.frombuffer(raw_i16, dtype=np.int16).astype(np.float32) / 32768.0
    clips = split_batched_voice_pcm(pcm_f32, expected_count=3)
    assert len(clips) == 3
    assert 1.1 <= clips[0].duration_seconds <= 1.4
    assert 0.6 <= clips[1].duration_seconds <= 0.9
    assert 1.4 <= clips[2].duration_seconds <= 1.7

    # Insufficient silence boundaries raises ValueError so caller retries/falls back cleanly
    with pytest.raises(ValueError, match="silence boundaries"):
        split_batched_voice_pcm(pcm_f32, expected_count=5)


@pytest.mark.asyncio
async def test_gemini_batched_tts_synthesizer_uses_four_calls_for_22_clips() -> None:
    profile = Settings().load_tenant_profile()
    script = await GaziantepQuizGenerator(llm_client=None).generate(profile, topic_key="sahinbey")
    call_count = 0

    def tts_handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        body = json.loads(request.content.decode("utf-8"))
        prompt_text = body["contents"][0]["parts"][0]["text"]
        n_items = prompt_text.count("\n\n...\n\n") + 1
        raw_pcm = _make_synthetic_batched_pcm(
            [1.1 if i % 2 == 0 else 0.7 for i in range(n_items)],
            sample_rate=24_000,
            gap_sec=1.9,
        )
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "inlineData": {
                                        "mimeType": "audio/L16;codec=pcm;rate=24000",
                                        "data": base64.b64encode(raw_pcm).decode("ascii"),
                                    }
                                }
                            ]
                        }
                    }
                ]
            },
        )

    synth = TurkishQuizVoiceoverSynthesizer(
        gemini_api_key="AIzaSyRealKeyForTest12345",
        gemini_atempo=1.0,
        transport=httpx.MockTransport(tts_handler),
    )
    track = await synth.synthesize_script(script)
    assert track is not None
    assert track.engine_name == "gemini-aoede"
    assert call_count == 4
    assert len(track.questions) == 10
    assert len(track.answers) == 10
    assert track.intro.duration_seconds > 0.5
    assert track.outro.duration_seconds > 0.4


@pytest.mark.asyncio
async def test_google_search_fact_checker_rejects_bad_candidate_and_tops_up() -> None:
    profile = Settings().load_tenant_profile()
    stub_llm = _StubQuizLLM()
    grounding_requests: list[dict[str, Any]] = []

    def fact_check_handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        grounding_requests.append(payload)
        user_msg = payload["contents"][0]["parts"][0]["text"]
        # Reject "Cevap 1" and "Cevap 2" whenever they appear in a 4-item focused chunk
        verdicts = []
        for line in user_msg.splitlines():
            if ". Soru: " in line and " | Cevap: " in line:
                local_idx = int(line.split(".", 1)[0].strip())
                ans = line.split(" | Cevap: ", 1)[1].strip()
                verdicts.append(
                    {
                        "index": local_idx,
                        "verdict": "REJECTED" if ans in {"Cevap 1", "Cevap 2"} else "VERIFIED",
                        "reason": "test",
                    }
                )
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {"content": {"parts": [{"text": f"```json\n{json.dumps(verdicts)}\n```"}]}}
                ]
            },
        )

    gen = GaziantepQuizGenerator(
        llm_client=stub_llm,
        gemini_api_key="AIzaSyRealKeyForTest12345",
        fact_check_transport=httpx.MockTransport(fact_check_handler),
    )
    script = await gen.generate(profile, topic_key="sahinbey")
    # 10 candidates split into 3 focused parallel chunks ([4, 4, 2])
    assert len(grounding_requests) == 3
    assert all(req["tools"] == [{"google_search": {}}] for req in grounding_requests)
    answers = [q.answer for q in script.questions]
    assert len(answers) == 10
    assert "Cevap 1" not in answers
    assert "Cevap 2" not in answers
    assert "Cevap 3" in answers


def test_voiced_timeline_sync_and_ducked_audio_mix(tmp_path: Path) -> None:
    def _clip(sec: float, freq: float = 330.0) -> VoiceClip:
        t = np.arange(int(sec * VOICE_SAMPLE_RATE), dtype=np.float32) / VOICE_SAMPLE_RATE
        return polish_voice_pcm(0.3 * np.sin(2.0 * np.pi * freq * t))

    vo = QuizVoiceoverTrack(
        engine_name="gemini-aoede",
        intro=_clip(1.8),
        questions=[_clip(2.6), _clip(3.1)],
        answers=[_clip(0.7), _clip(1.0)],
        outro=_clip(2.2),
    )
    tl = build_quiz_timeline(2, vo)
    assert tl.intro_end >= 2.2
    for slot in tl.questions:
        assert slot.countdown_start > slot.q_voice_end
        assert pytest.approx(slot.countdown_end - slot.countdown_start, abs=1e-3) == (
            VOICED_COUNTDOWN_DURATION
        )
        assert slot.a_voice_start > slot.countdown_end
        assert slot.end > slot.a_voice_end

    wav_path = tmp_path / "voiced_mix.wav"
    synthesize_quiz_audio_wav(wav_path, num_questions=2, timeline=tl, voiceover=vo)
    with wave.open(str(wav_path), "rb") as wf:
        assert wf.getnchannels() == 2
        assert wf.getframerate() == AUDIO_SAMPLE_RATE
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
    assert int(np.max(np.abs(pcm))) > 5000


def test_telegram_review_message_includes_editor_checklist(tmp_path: Path) -> None:
    req = EditorialReviewRequest(
        post_id=uuid4(),
        title="ŞAHİNBEY SORU-CEVAP",
        category=EventCategory.BELEDIYE,
        district="Şahinbey",
        neighborhood=None,
        urgency_score=8,
        explore_score=80.0,
        template_type=TemplateType.VIRAL_CAROUSEL,
        image_paths=[_write_tiny_jpg(tmp_path / "c.jpg")],
        caption="Sen kaçını bildin?",
        video_path=tmp_path / "v.mp4",
        review_notes="🎙️ Ses: gemini-aoede\n1. Soru 1? → Şahinbey",
    )
    msg_html = format_review_message(req)
    assert "Editör Kontrol Listesi" in msg_html
    assert "1. Soru 1? → Şahinbey" in msg_html
    assert "Editör Kontrol Listesi" not in req.caption
