"""Studio-quality Turkish TTS voiceover synthesizer (4-batch Gemini Aoede + Edge Emel backup)."""

from __future__ import annotations

import asyncio
import base64
import itertools
import subprocess
from dataclasses import dataclass
from typing import Literal

import httpx
import numpy as np
import structlog

from newsroom.application.dto.visual_cards import QuizReelScript

logger = structlog.get_logger(__name__)

VOICE_SAMPLE_RATE = 48_000
GEMINI_TTS_MODEL = "gemini-2.5-flash-preview-tts"
GEMINI_TTS_URL = (
    f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_TTS_MODEL}:generateContent"
)
DEFAULT_GEMINI_VOICE = "Aoede"
DEFAULT_EDGE_VOICE = "tr-TR-EmelNeural"
DEFAULT_GEMINI_ATEMPO = 1.10

UtteranceKind = Literal["intro", "question", "answer", "outro"]

_PLACEHOLDER_PREFIXES = ("your_", "changeme", "sk-placeholder")


def _is_valid_api_key(key: str) -> bool:
    cleaned = key.strip()
    if not cleaned:
        return False
    lowered = cleaned.lower()
    return not any(lowered.startswith(prefix) for prefix in _PLACEHOLDER_PREFIXES)


@dataclass(frozen=True, slots=True)
class VoiceClip:
    """Normalized 48kHz mono float32 spoken utterance with exact measured duration."""

    pcm_f32: np.ndarray
    duration_seconds: float


@dataclass(frozen=True, slots=True)
class QuizVoiceoverTrack:
    """Complete single-voice Turkish narration set for a 10-question Quiz Reel."""

    engine_name: str
    intro: VoiceClip
    questions: list[VoiceClip]
    answers: list[VoiceClip]
    outro: VoiceClip


def _resample_linear(pcm: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Pure-NumPy linear resampler (fast, exact 2x for 24kHz -> 48kHz Gemini PCM)."""
    if src_rate == dst_rate or pcm.size == 0:
        return pcm.astype(np.float32, copy=False)
    dst_len = round(pcm.size * (dst_rate / src_rate))
    if dst_len <= 1:
        return pcm.astype(np.float32, copy=False)
    x_old = np.linspace(0.0, 1.0, pcm.size, dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, dst_len, dtype=np.float64)
    return np.asarray(np.interp(x_new, x_old, pcm), dtype=np.float32)


def _apply_atempo_48k(pcm: np.ndarray, tempo: float) -> np.ndarray:
    """Apply subtle pitch-preserving tempo boost via FFmpeg `atempo` for brisk Reels cadence."""
    if abs(tempo - 1.0) < 0.01 or pcm.size == 0:
        return pcm
    clamped = max(0.75, min(1.35, tempo))
    proc = subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-f",
            "f32le",
            "-ar",
            str(VOICE_SAMPLE_RATE),
            "-ac",
            "1",
            "-i",
            "pipe:0",
            "-filter:a",
            f"atempo={clamped:.3f}",
            "-f",
            "f32le",
            "-acodec",
            "pcm_f32le",
            "-ac",
            "1",
            "-ar",
            str(VOICE_SAMPLE_RATE),
            "pipe:1",
        ],
        input=pcm.astype(np.float32, copy=False).tobytes(),
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout:
        return pcm
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def polish_voice_pcm(
    pcm: np.ndarray,
    *,
    sample_rate: int = VOICE_SAMPLE_RATE,
    silence_threshold: float = 0.009,
    target_rms: float = 0.19,
) -> VoiceClip:
    """Trim dead air, apply anti-click fades, and normalize speech loudness for mobile speakers."""
    arr = np.asarray(pcm, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return VoiceClip(pcm_f32=np.zeros(0, dtype=np.float32), duration_seconds=0.0)

    # Remove DC offset
    arr = arr - float(np.mean(arr))

    # Silence trim with tight breathing pads (35ms head, 55ms tail)
    active = np.flatnonzero(np.abs(arr) >= silence_threshold)
    if active.size > 0:
        pad_head = int(0.035 * sample_rate)
        pad_tail = int(0.055 * sample_rate)
        start = max(0, int(active[0]) - pad_head)
        end = min(arr.size, int(active[-1]) + pad_tail)
        arr = arr[start:end]

    # RMS loudness normalization with soft limiter knee to keep narration crisp & distortion-free
    rms = float(np.sqrt(np.mean(arr * arr))) if arr.size > 0 else 0.0
    if rms > 1e-4:
        gain = min(5.0, target_rms / rms)
        arr = arr * gain
        arr = np.tanh(arr * 0.92).astype(np.float32) * 0.94

    # 12ms linear fade-in / fade-out so clip edges never pop
    fade_n = min(arr.size // 4, int(0.012 * sample_rate))
    if fade_n > 1:
        arr = arr.copy()
        arr[:fade_n] *= np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
        arr[-fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)

    duration = float(arr.size) / float(sample_rate)
    return VoiceClip(pcm_f32=arr, duration_seconds=duration)


def split_batched_voice_pcm(
    pcm_48k: np.ndarray,
    expected_count: int,
    *,
    sample_rate: int = VOICE_SAMPLE_RATE,
    min_boundary_gap_seconds: float = 0.65,
    silence_rms: float = 0.010,
) -> list[VoiceClip]:
    """Split a pause-separated batched TTS recording into exactly `expected_count` polished clips.

    Locates the `(expected_count - 1)` longest internal silence intervals and verifies a clean
    separation margin against shorter intra-sentence pauses so clips never misalign.
    """
    if expected_count <= 0:
        return []
    arr = np.asarray(pcm_48k, dtype=np.float32).reshape(-1)
    if expected_count == 1:
        return [polish_voice_pcm(arr, sample_rate=sample_rate)]

    frame_ms = 0.02
    frame_n = int(sample_rate * frame_ms)
    n_frames = arr.size // frame_n
    if n_frames < 10:
        msg = "Batched TTS audio too short to split."
        raise ValueError(msg)

    trimmed = arr[: n_frames * frame_n].reshape(n_frames, frame_n)
    rms = np.sqrt(np.mean(trimmed * trimmed, axis=1))
    is_sil = rms < silence_rms
    active_idx = np.flatnonzero(~is_sil)
    if active_idx.size == 0:
        msg = "Batched TTS audio is completely silent."
        raise ValueError(msg)

    first_a = int(active_idx[0])
    last_a = int(active_idx[-1])
    gaps: list[tuple[float, int, int]] = []
    i = first_a
    while i <= last_a:
        if is_sil[i]:
            j = i
            while j <= last_a and is_sil[j]:
                j += 1
            gaps.append(((j - i) * frame_ms, i * frame_n, j * frame_n))
            i = j
        else:
            i += 1

    needed = expected_count - 1
    if len(gaps) < needed:
        msg = f"Expected at least {needed} silence boundaries, found {len(gaps)}."
        raise ValueError(msg)

    gaps.sort(key=lambda g: g[0], reverse=True)
    shortest_boundary = gaps[needed - 1][0]
    if shortest_boundary < min_boundary_gap_seconds:
        msg = (
            f"Shortest boundary silence ({shortest_boundary:.2f}s) below threshold "
            f"({min_boundary_gap_seconds:.2f}s)."
        )
        raise ValueError(msg)

    if len(gaps) > needed:
        next_gap = gaps[needed][0]
        if next_gap >= 0.50 and shortest_boundary < (next_gap * 1.45):
            msg = (
                f"Ambiguous silence separation: boundary={shortest_boundary:.2f}s vs "
                f"intra-sentence={next_gap:.2f}s."
            )
            raise ValueError(msg)

    split_gaps = sorted(gaps[:needed], key=lambda g: g[1])
    cuts = (
        [first_a * frame_n]
        + [(g[1] + g[2]) // 2 for g in split_gaps]
        + [min(arr.size, (last_a + 1) * frame_n)]
    )
    return [
        polish_voice_pcm(arr[start:end], sample_rate=sample_rate)
        for start, end in itertools.pairwise(cuts)
    ]


def _decode_mp3_bytes_to_48k_f32(mp3_bytes: bytes) -> np.ndarray:
    """Decode Edge TTS MP3 bytes to 48kHz mono float32 via FFmpeg pipe."""
    proc = subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-f",
            "mp3",
            "-i",
            "pipe:0",
            "-f",
            "f32le",
            "-acodec",
            "pcm_f32le",
            "-ac",
            "1",
            "-ar",
            str(VOICE_SAMPLE_RATE),
            "pipe:1",
        ],
        input=mp3_bytes,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        msg = f"FFmpeg failed decoding Edge TTS MP3: {err}"
        raise RuntimeError(msg)
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def _format_utterance_line(text: str, kind: UtteranceKind) -> str:
    cleaned = text.strip()
    if kind == "answer" and not cleaned.endswith((".", "!", "?")):
        return f"{cleaned}."
    return cleaned


def _format_gemini_batch_prompt(batch: list[tuple[UtteranceKind, str]]) -> str:
    lines = [_format_utterance_line(text, kind) for kind, text in batch]
    joined = "\n\n...\n\n".join(lines)
    return (
        "Tempolu, enerjik, sıcak ve doğal bir Türkçe Instagram Reels bilgi yarışması sunucusu gibi "
        "oku. Sorularda merak uyandıran soru tonlaması, cevaplarda net ve kendinden emin vurgu "
        "kullan. Aşağıdaki her satırı sırayla oku; satırlar arasında belirgin ve uzun (en az 1.8 "
        "saniye) bir sessizlik bırak. Ekstra hiçbir açıklama, giriş veya numara ekleme:\n\n"
        f"{joined}"
    )


def _max_sane_duration(text: str, kind: UtteranceKind) -> float:
    """Upper bound catching rare TTS prompt-echo glitches before shipping audio."""
    base = 3.2 if kind == "answer" else 4.2
    return max(base, len(text.strip()) * 0.14 + 2.4)


def _partition_batches(
    utterances: list[tuple[UtteranceKind, str]],
    *,
    max_batch_size: int = 6,
) -> list[list[tuple[UtteranceKind, str]]]:
    """Split 22 utterances into 4 balanced batches ([6, 6, 5, 5]) staying well below 10 RPM."""
    total = len(utterances)
    if total <= max_batch_size:
        return [utterances]
    n_batches = (total + max_batch_size - 1) // max_batch_size
    base_size, rem = divmod(total, n_batches)
    batches: list[list[tuple[UtteranceKind, str]]] = []
    idx = 0
    for b in range(n_batches):
        size = base_size + (1 if b < rem else 0)
        batches.append(utterances[idx : idx + size])
        idx += size
    return batches


class TurkishQuizVoiceoverSynthesizer:
    """Generates a single-voice Turkish narration track with Gemini Aoede primary + Edge Emel."""

    def __init__(
        self,
        *,
        gemini_api_key: str = "",
        gemini_voice: str = DEFAULT_GEMINI_VOICE,
        gemini_atempo: float = DEFAULT_GEMINI_ATEMPO,
        edge_voice: str = DEFAULT_EDGE_VOICE,
        edge_rate: str = "+12%",
        max_concurrency: int = 4,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.gemini_api_key = gemini_api_key.strip()
        self.gemini_voice = gemini_voice
        self.gemini_atempo = gemini_atempo
        self.edge_voice = edge_voice
        self.edge_rate = edge_rate
        self.max_concurrency = max(1, max_concurrency)
        self._transport = transport

    async def _synthesize_gemini_batch(
        self,
        client: httpx.AsyncClient,
        sem: asyncio.Semaphore,
        batch: list[tuple[UtteranceKind, str]],
    ) -> list[VoiceClip]:
        prompt = _format_gemini_batch_prompt(batch)
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "responseModalities": ["AUDIO"],
                "speechConfig": {
                    "voiceConfig": {
                        "prebuiltVoiceConfig": {"voiceName": self.gemini_voice},
                    }
                },
            },
        }
        last_err: Exception | None = None

        for attempt in range(1, 4):
            async with sem:
                try:
                    resp = await client.post(
                        GEMINI_TTS_URL,
                        headers={"x-goog-api-key": self.gemini_api_key},
                        json=payload,
                    )
                    if resp.status_code in {429, 500, 502, 503, 504}:
                        last_err = RuntimeError(
                            f"Gemini TTS HTTP {resp.status_code}: {resp.text[:180]}"
                        )
                    else:
                        resp.raise_for_status()
                        body = resp.json()
                        cand = body["candidates"][0]
                        part = cand["content"]["parts"][0]["inlineData"]
                        raw_pcm = base64.b64decode(part["data"])
                        samples_i16 = np.frombuffer(raw_pcm, dtype=np.int16)
                        samples_f32 = samples_i16.astype(np.float32) / 32768.0
                        mime = str(part.get("mimeType", "audio/L16;codec=pcm;rate=24000"))
                        src_rate = 24_000
                        if "rate=" in mime:
                            try:
                                src_rate = int(mime.split("rate=", 1)[1].split(";", 1)[0])
                            except ValueError:
                                src_rate = 24_000
                        pcm_48k = _resample_linear(samples_f32, src_rate, VOICE_SAMPLE_RATE)
                        raw_clips = split_batched_voice_pcm(pcm_48k, len(batch))
                        polished_clips: list[VoiceClip] = []
                        all_sane = True
                        for (kind, text), raw_clip in zip(batch, raw_clips, strict=True):
                            sped = _apply_atempo_48k(raw_clip.pcm_f32, self.gemini_atempo)
                            final_clip = polish_voice_pcm(sped)
                            max_sane = _max_sane_duration(text, kind)
                            if not (0.20 <= final_clip.duration_seconds <= max_sane):
                                all_sane = False
                                last_err = RuntimeError(
                                    f"Gemini TTS clip duration out of bounds "
                                    f"({final_clip.duration_seconds:.2f}s for {kind})"
                                )
                                break
                            polished_clips.append(final_clip)
                        if all_sane:
                            return polished_clips
                except Exception as exc:
                    last_err = exc

            if attempt < 3:
                await asyncio.sleep(1.5 * attempt)

        assert last_err is not None
        raise last_err

    async def _synthesize_edge_clip(
        self,
        sem: asyncio.Semaphore,
        text: str,
    ) -> VoiceClip:
        import edge_tts

        last_err: Exception | None = None
        for attempt in range(1, 4):
            async with sem:
                try:
                    comm = edge_tts.Communicate(
                        text.strip(),
                        voice=self.edge_voice,
                        rate=self.edge_rate,
                    )
                    chunks: list[bytes] = []
                    async for chunk in comm.stream():
                        if chunk.get("type") == "audio":
                            audio_bytes = chunk.get("data")
                            if isinstance(audio_bytes, bytes):
                                chunks.append(audio_bytes)
                    if not chunks:
                        msg = f"Edge TTS returned empty audio for: {text[:40]}"
                        raise RuntimeError(msg)
                    pcm_48k = _decode_mp3_bytes_to_48k_f32(b"".join(chunks))
                    clip = polish_voice_pcm(pcm_48k)
                    if clip.duration_seconds >= 0.15:
                        return clip
                    last_err = RuntimeError("Edge TTS clip too short after silence trim")
                except Exception as exc:
                    last_err = exc
            if attempt < 3:
                await asyncio.sleep(0.8 * attempt)

        assert last_err is not None
        raise last_err

    def _build_utterances(self, script: QuizReelScript) -> list[tuple[UtteranceKind, str]]:
        intro_text = f"{script.hook_line_muted} {script.hook_line_accent}"
        outro_text = f"{script.outro_headline} {script.outro_cta}"
        items: list[tuple[UtteranceKind, str]] = [("intro", intro_text)]
        for q in script.questions:
            items.append(("question", q.question))
            items.append(("answer", q.answer))
        items.append(("outro", outro_text))
        return items

    @staticmethod
    def _assemble_track(
        engine_name: str,
        clips: list[VoiceClip],
        num_questions: int,
    ) -> QuizVoiceoverTrack:
        intro_clip = clips[0]
        q_clips: list[VoiceClip] = []
        a_clips: list[VoiceClip] = []
        for idx in range(num_questions):
            q_clips.append(clips[1 + idx * 2])
            a_clips.append(clips[2 + idx * 2])
        outro_clip = clips[-1]
        return QuizVoiceoverTrack(
            engine_name=engine_name,
            intro=intro_clip,
            questions=q_clips,
            answers=a_clips,
            outro=outro_clip,
        )

    async def synthesize_script(self, script: QuizReelScript) -> QuizVoiceoverTrack | None:
        """Synthesize all utterances using ONE consistent voice (4-batch Gemini -> Edge Emel)."""
        utterances = self._build_utterances(script)
        num_q = len(script.questions)

        # 1. Primary: 4-batch Gemini 2.5 Flash Native TTS (Aoede) — stays well below 10 RPM!
        if _is_valid_api_key(self.gemini_api_key):
            batches = _partition_batches(utterances, max_batch_size=6)
            sem = asyncio.Semaphore(min(self.max_concurrency, len(batches)))
            try:
                async with httpx.AsyncClient(
                    timeout=55.0,
                    transport=self._transport,
                ) as client:
                    batch_results = await asyncio.gather(
                        *(self._synthesize_gemini_batch(client, sem, batch) for batch in batches)
                    )
                flat_clips = [clip for group in batch_results for clip in group]
                track = self._assemble_track(
                    f"gemini-{self.gemini_voice.lower()}",
                    flat_clips,
                    num_q,
                )
                logger.info(
                    "quiz_tts.synthesized",
                    engine=track.engine_name,
                    batches=len(batches),
                    clips=len(flat_clips),
                    intro_s=round(track.intro.duration_seconds, 2),
                )
                return track
            except Exception as exc:
                logger.warning(
                    "quiz_tts.gemini_failed_falling_back_to_edge",
                    voice=self.gemini_voice,
                    error=str(exc)[:220],
                )

        # 2. Automatic Backup: Microsoft Edge Neural TTS (tr-TR-EmelNeural, $0)
        sem_edge = asyncio.Semaphore(max(4, self.max_concurrency))
        try:
            edge_clips = list(
                await asyncio.gather(
                    *(self._synthesize_edge_clip(sem_edge, text) for _, text in utterances)
                )
            )
            track = self._assemble_track(f"edge-{self.edge_voice.lower()}", edge_clips, num_q)
            logger.info(
                "quiz_tts.synthesized",
                engine=track.engine_name,
                clips=len(edge_clips),
                intro_s=round(track.intro.duration_seconds, 2),
            )
            return track
        except Exception as exc:
            logger.warning("quiz_tts.all_engines_failed", error=str(exc)[:220])
            return None
