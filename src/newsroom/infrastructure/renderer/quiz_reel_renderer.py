"""1080x1920 30fps Programmatic Motion-Graphics Quiz Reels Engine (Pillow + NumPy + FFmpeg)."""

from __future__ import annotations

import math
import subprocess
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import structlog
from PIL import Image, ImageDraw, ImageFont

from newsroom.application.dto.visual_cards import QuizReelScript
from newsroom.infrastructure.renderer.quiz_tts import QuizVoiceoverTrack, VoiceClip

logger = structlog.get_logger(__name__)

REEL_WIDTH = 1080
REEL_HEIGHT = 1920
REEL_FPS = 30
AUDIO_SAMPLE_RATE = 48_000

# Editorial Warm Cream + Şahinbey Crimson-Burgundy Palette
BG_CREAM = (250, 248, 245)
CRIMSON = (150, 27, 38)
CIRCLE_FILL = (241, 233, 231)
TEXT_CHARCOAL = (30, 35, 43)
TEXT_MUTED = (138, 132, 126)
TEXT_FAINT = (186, 179, 173)
DIVIDER_COLOR = (231, 224, 219)
WHITE = (255, 255, 255)

# Choreography defaults (seconds)
INTRO_DURATION = 2.8
QUESTION_DURATION = 3.8
COUNTDOWN_START = 0.30
COUNTDOWN_END = 2.55
VOICED_COUNTDOWN_DURATION = 2.30
OUTRO_DURATION = 3.0


@dataclass(frozen=True, slots=True)
class QuestionTiming:
    """Exact start/end boundaries for a single question slot in the Reel timeline."""

    index: int
    start: float
    q_voice_start: float
    q_voice_end: float
    countdown_start: float
    countdown_end: float
    a_voice_start: float
    a_voice_end: float
    end: float


@dataclass(frozen=True, slots=True)
class QuizReelTimeline:
    """Complete frame-and-audio timeline synced to spoken voiceover (or fixed fallback)."""

    intro_voice_start: float
    intro_voice_end: float
    intro_end: float
    questions: tuple[QuestionTiming, ...]
    outro_start: float
    outro_voice_start: float
    outro_voice_end: float
    total_duration: float


def build_quiz_timeline(
    num_questions: int,
    voiceover: QuizVoiceoverTrack | None = None,
) -> QuizReelTimeline:
    """Build a deterministic timeline synced to spoken clip lengths (or fixed fallback)."""
    if voiceover is None:
        slots: list[QuestionTiming] = []
        cursor = INTRO_DURATION
        for idx in range(num_questions):
            s = cursor
            slots.append(
                QuestionTiming(
                    index=idx,
                    start=s,
                    q_voice_start=s,
                    q_voice_end=s + COUNTDOWN_START,
                    countdown_start=s + COUNTDOWN_START,
                    countdown_end=s + COUNTDOWN_END,
                    a_voice_start=s + COUNTDOWN_END,
                    a_voice_end=s + QUESTION_DURATION,
                    end=s + QUESTION_DURATION,
                )
            )
            cursor = s + QUESTION_DURATION
        return QuizReelTimeline(
            intro_voice_start=0.0,
            intro_voice_end=INTRO_DURATION,
            intro_end=INTRO_DURATION,
            questions=tuple(slots),
            outro_start=cursor,
            outro_voice_start=cursor,
            outro_voice_end=cursor + OUTRO_DURATION,
            total_duration=cursor + OUTRO_DURATION,
        )

    intro_v_start = 0.20
    intro_v_end = intro_v_start + voiceover.intro.duration_seconds
    intro_end = max(2.2, intro_v_end + 0.35)

    voiced_slots: list[QuestionTiming] = []
    cursor = intro_end
    for idx in range(num_questions):
        q_dur = voiceover.questions[idx].duration_seconds if idx < len(voiceover.questions) else 2.2
        a_dur = voiceover.answers[idx].duration_seconds if idx < len(voiceover.answers) else 1.0
        s = cursor
        q_v_start = s + 0.20
        q_v_end = q_v_start + q_dur
        cd_start = q_v_end + 0.12
        cd_end = cd_start + VOICED_COUNTDOWN_DURATION
        a_v_start = cd_end + 0.08
        a_v_end = a_v_start + a_dur
        slot_end = max(cd_end + 1.25, a_v_end + 0.42)
        voiced_slots.append(
            QuestionTiming(
                index=idx,
                start=s,
                q_voice_start=q_v_start,
                q_voice_end=q_v_end,
                countdown_start=cd_start,
                countdown_end=cd_end,
                a_voice_start=a_v_start,
                a_voice_end=a_v_end,
                end=slot_end,
            )
        )
        cursor = slot_end

    outro_start = cursor
    outro_v_start = outro_start + 0.25
    outro_v_end = outro_v_start + voiceover.outro.duration_seconds
    total_dur = max(outro_start + 3.2, outro_v_end + 0.85)
    return QuizReelTimeline(
        intro_voice_start=intro_v_start,
        intro_voice_end=intro_v_end,
        intro_end=intro_end,
        questions=tuple(voiced_slots),
        outro_start=outro_start,
        outro_voice_start=outro_v_start,
        outro_voice_end=outro_v_end,
        total_duration=total_dur,
    )


def _ease_out_cubic(x: float) -> float:
    t = max(0.0, min(1.0, x))
    return 1.0 - (1.0 - t) ** 3


def _ease_in_out_sine(x: float) -> float:
    t = max(0.0, min(1.0, x))
    return -(math.cos(math.pi * t) - 1.0) / 2.0


def _ease_out_back(x: float) -> float:
    t = max(0.0, min(1.0, x))
    c1 = 1.70158
    c3 = c1 + 1.0
    return 1.0 + c3 * ((t - 1.0) ** 3) + c1 * ((t - 1.0) ** 2)


def _blend_rgb(
    fg: tuple[int, int, int],
    bg: tuple[int, int, int],
    alpha: float,
) -> tuple[int, int, int]:
    a = max(0.0, min(1.0, alpha))
    return (
        round(fg[0] * a + bg[0] * (1.0 - a)),
        round(fg[1] * a + bg[1] * (1.0 - a)),
        round(fg[2] * a + bg[2] * (1.0 - a)),
    )


def _default_fonts_dir() -> Path:
    cwd_candidate = Path("assets/fonts")
    if cwd_candidate.is_dir():
        return cwd_candidate
    return Path(__file__).resolve().parents[4] / "assets" / "fonts"


def _default_logo_path() -> Path:
    cwd_candidate = Path("templates/assets/logo.jpg")
    if cwd_candidate.is_file():
        return cwd_candidate
    return Path(__file__).resolve().parents[4] / "templates" / "assets" / "logo.jpg"


def _load_font(fonts_dir: Path, filename: str, size: int) -> ImageFont.FreeTypeFont:
    path = fonts_dir / filename
    if path.is_file():
        return ImageFont.truetype(str(path), size)
    # Fallback to any available TTF in assets/fonts
    for fallback in sorted(fonts_dir.glob("*.ttf")):
        return ImageFont.truetype(str(fallback), size)
    msg = f"No bundled TTF font found in {fonts_dir}"
    raise FileNotFoundError(msg)


def _wrap_text(
    text: str,
    font: ImageFont.FreeTypeFont,
    max_width: int,
) -> list[str]:
    words = text.split()
    if not words:
        return []
    lines: list[str] = []
    current = words[0]
    for word in words[1:]:
        candidate = f"{current} {word}"
        bbox = font.getbbox(candidate)
        if (bbox[2] - bbox[0]) <= max_width:
            current = candidate
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


def _draw_tracked_centered(
    draw: ImageDraw.ImageDraw,
    center_x: float,
    center_y: float,
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: tuple[int, int, int],
    tracking: float = 0.0,
) -> None:
    """Draw horizontally centered text with crisp positive letter-spacing."""
    if tracking <= 0.0:
        draw.text((center_x, center_y), text, font=font, fill=fill, anchor="mm")
        return
    char_widths = [font.getlength(ch) for ch in text]
    total_w = sum(char_widths) + tracking * max(0, len(text) - 1)
    cursor_x = center_x - total_w / 2.0
    for ch, w in zip(text, char_widths, strict=True):
        draw.text((cursor_x + w / 2.0, center_y), ch, font=font, fill=fill, anchor="mm")
        cursor_x += w + tracking


def _make_circular_logo(
    logo_path: Path, size: int, *, ring_color: tuple[int, int, int]
) -> Image.Image:
    """Render a crisp 2x-supersampled circular brand logo badge on transparent RGBA."""
    ss = 2
    s = size * ss
    badge = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    draw = ImageDraw.Draw(badge)

    # Outer subtle crimson ring + dark inner plate
    draw.ellipse((0, 0, s - 1, s - 1), fill=(*ring_color, 255))
    pad = int(4 * ss)
    draw.ellipse((pad, pad, s - 1 - pad, s - 1 - pad), fill=(10, 12, 16, 255))

    if logo_path.is_file():
        raw_logo = Image.open(logo_path).convert("RGBA")
        inner = s - int(16 * ss)
        raw_logo.thumbnail((inner, inner), Image.Resampling.LANCZOS)
        ox = (s - raw_logo.width) // 2
        oy = (s - raw_logo.height) // 2
        mask = Image.new("L", (s, s), 0)
        ImageDraw.Draw(mask).ellipse((pad, pad, s - 1 - pad, s - 1 - pad), fill=255)
        logo_layer = Image.new("RGBA", (s, s), (0, 0, 0, 0))
        logo_layer.paste(raw_logo, (ox, oy), raw_logo)
        badge.paste(logo_layer, (0, 0), mask)

    return badge.resize((size, size), Image.Resampling.LANCZOS)


def _make_supersampled_circle(
    radius: int,
    fill: tuple[int, int, int, int],
) -> Image.Image:
    ss = 2
    diam = radius * 2
    hi = Image.new("RGBA", (diam * ss, diam * ss), (0, 0, 0, 0))
    ImageDraw.Draw(hi).ellipse((0, 0, diam * ss - 1, diam * ss - 1), fill=fill)
    return hi.resize((diam, diam), Image.Resampling.LANCZOS)


def _make_supersampled_arc(
    radius: int,
    width: int,
    start_deg: float,
    end_deg: float,
    color: tuple[int, int, int, int],
) -> Image.Image:
    ss = 2
    pad = width + 4
    box_size = (radius + pad) * 2
    hi_size = box_size * ss
    hi = Image.new("RGBA", (hi_size, hi_size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(hi)
    inset = pad * ss
    draw.arc(
        (inset, inset, hi_size - 1 - inset, hi_size - 1 - inset),
        start=start_deg,
        end=end_deg,
        fill=color,
        width=width * ss,
    )
    return hi.resize((box_size, box_size), Image.Resampling.LANCZOS)


def _make_supersampled_pill(
    width: int,
    height: int,
    fill: tuple[int, int, int, int],
) -> Image.Image:
    ss = 2
    hi = Image.new("RGBA", (width * ss, height * ss), (0, 0, 0, 0))
    ImageDraw.Draw(hi).rounded_rectangle(
        (0, 0, width * ss - 1, height * ss - 1),
        radius=(height * ss) // 2,
        fill=fill,
    )
    return hi.resize((width, height), Image.Resampling.LANCZOS)


def synthesize_quiz_audio_wav(
    wav_path: Path,
    *,
    num_questions: int = 10,
    total_duration: float | None = None,
    timeline: QuizReelTimeline | None = None,
    voiceover: QuizVoiceoverTrack | None = None,
) -> Path:
    """Synthesize broadcast-grade 48kHz stereo WAV (ducked ambient + ticks + chimes + voiceover)."""
    tl = timeline or build_quiz_timeline(num_questions, voiceover)
    dur = total_duration if total_duration is not None else tl.total_duration
    n_samples = int(dur * AUDIO_SAMPLE_RATE)
    t = np.arange(n_samples, dtype=np.float32) / AUDIO_SAMPLE_RATE
    bed = np.zeros(n_samples, dtype=np.float32)
    sfx = np.zeros(n_samples, dtype=np.float32)
    voice = np.zeros(n_samples, dtype=np.float32)
    duck_mask = np.ones(n_samples, dtype=np.float32)

    # 1. Subtle warm editorial ambient chord bed (Am7 / Fmaj7 / Cmaj / G cycling)
    chords = [
        (220.00, 261.63, 329.63, 392.00),  # Am7
        (174.61, 220.00, 261.63, 329.63),  # Fmaj7
        (130.81, 196.00, 261.63, 329.63),  # Cmaj
        (196.00, 246.94, 293.66, 392.00),  # G
    ]
    chord_len = 4.0
    bed_amp = 0.015 if voiceover is not None else 0.022
    for idx in range(math.ceil(dur / chord_len)):
        start_s = int(idx * chord_len * AUDIO_SAMPLE_RATE)
        end_s = min(n_samples, int((idx + 1) * chord_len * AUDIO_SAMPLE_RATE))
        if start_s >= end_s:
            break
        seg_t = t[start_s:end_s] - (idx * chord_len)
        env = np.sin(np.pi * np.clip(seg_t / chord_len, 0.0, 1.0)) ** 0.65
        chord_sig = np.zeros_like(seg_t)
        for freq in chords[idx % len(chords)]:
            chord_sig += np.sin(2.0 * np.pi * freq * seg_t)
        bed[start_s:end_s] += bed_amp * env * chord_sig

    def _add_tone(
        start_sec: float, freq: float, length_sec: float, amp: float, decay: float
    ) -> None:
        s0 = int(start_sec * AUDIO_SAMPLE_RATE)
        s1 = min(n_samples, s0 + int(length_sec * AUDIO_SAMPLE_RATE))
        if s0 < 0 or s0 >= s1:
            return
        lt = np.arange(s1 - s0, dtype=np.float32) / AUDIO_SAMPLE_RATE
        attack = np.clip(lt / 0.006, 0.0, 1.0)
        env = attack * np.exp(-lt * decay)
        wave_sig = np.sin(2.0 * np.pi * freq * lt) + 0.25 * np.sin(4.0 * np.pi * freq * lt)
        sfx[s0:s1] += amp * env * wave_sig

    def _place_voice(start_sec: float, clip: VoiceClip) -> None:
        if clip.pcm_f32.size == 0:
            return
        s0 = int(start_sec * AUDIO_SAMPLE_RATE)
        if s0 >= n_samples:
            return
        s1 = min(n_samples, s0 + clip.pcm_f32.size)
        if s0 < 0 or s1 <= s0:
            return
        voice[s0:s1] += clip.pcm_f32[: s1 - s0]
        # Smooth sidechain ducking on the music bed during spoken narration (100ms ramp)
        ramp = int(0.10 * AUDIO_SAMPLE_RATE)
        duck_floor = 0.30
        d0 = max(0, s0 - ramp)
        d1 = min(n_samples, s1 + ramp)
        duck_mask[s0:s1] = np.minimum(duck_mask[s0:s1], duck_floor)
        if s0 > d0:
            down = np.linspace(1.0, duck_floor, s0 - d0, dtype=np.float32)
            duck_mask[d0:s0] = np.minimum(duck_mask[d0:s0], down)
        if d1 > s1:
            up = np.linspace(duck_floor, 1.0, d1 - s1, dtype=np.float32)
            duck_mask[s1:d1] = np.minimum(duck_mask[s1:d1], up)

    # 2. Opening soft chime
    _add_tone(0.08, 523.25, 0.40, 0.11, 7.5)  # C5
    _add_tone(0.18, 659.25, 0.45, 0.11, 6.5)  # E5

    # 3. Per-question synced countdown wood-ticks + warm answer reveal marimba chime
    for slot in tl.questions:
        cd_len = max(0.5, slot.countdown_end - slot.countdown_start)
        for frac, freq in ((0.22, 880.0), (0.52, 880.0), (0.82, 1046.5)):
            _add_tone(slot.countdown_start + cd_len * frac, freq, 0.06, 0.10, 55.0)
        # Answer reveal warm two-note marimba chime right as crimson pill pops in
        _add_tone(slot.countdown_end, 587.33, 0.32, 0.16, 9.5)  # D5
        _add_tone(slot.countdown_end + 0.07, 880.00, 0.42, 0.15, 7.5)  # A5

    # 4. Closing celebratory triad
    for step, freq in enumerate((523.25, 659.25, 783.99, 1046.50)):
        _add_tone(tl.outro_start + 0.08 + step * 0.07, freq, 1.0, 0.10, 3.8)

    # 5. Overlay spoken Turkish voiceover clips at exact timeline anchors
    if voiceover is not None:
        _place_voice(tl.intro_voice_start, voiceover.intro)
        for slot in tl.questions:
            if slot.index < len(voiceover.questions):
                _place_voice(slot.q_voice_start, voiceover.questions[slot.index])
            if slot.index < len(voiceover.answers):
                _place_voice(slot.a_voice_start, voiceover.answers[slot.index])
        _place_voice(tl.outro_voice_start, voiceover.outro)

    mix = (bed * duck_mask) + sfx + (voice * 0.85)

    # Gentle fade-out on final 0.45s & broadcast soft-clip mastering
    fade_n = min(n_samples, int(0.45 * AUDIO_SAMPLE_RATE))
    if fade_n > 0:
        mix[-fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)

    normalized = np.tanh(mix * 1.05) * 0.88
    pcm = np.clip(normalized * 32767.0, -32767, 32767).astype(np.int16)
    stereo = np.column_stack((pcm, pcm)).ravel()

    wav_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(AUDIO_SAMPLE_RATE)
        wf.writeframes(stereo.tobytes())
    return wav_path


@dataclass(frozen=True, slots=True)
class RenderedQuizReel:
    """Output artifacts produced by `QuizReelVideoRenderer`."""

    video_path: Path
    cover_jpg_path: Path
    duration_seconds: float
    frame_count: int
    voice_engine: str = "silent"


class QuizReelVideoRenderer:
    """Renders 1080x1920 30fps Meta-compliant Quiz Reels MP4 + 4:5 cover JPEG."""

    def __init__(
        self,
        *,
        fonts_dir: Path | None = None,
        logo_path: Path | None = None,
        fps: int = REEL_FPS,
    ) -> None:
        self.fonts_dir = fonts_dir or _default_fonts_dir()
        self.logo_path = logo_path or _default_logo_path()
        self.fps = fps

        # Pre-load crisp Turkish-enabled fonts once
        self._font_header = _load_font(self.fonts_dir, "Montserrat-700.ttf", 25)
        self._font_counter = _load_font(self.fonts_dir, "Montserrat-700.ttf", 25)
        self._font_step = _load_font(self.fonts_dir, "Montserrat-700.ttf", 26)
        self._font_clue = _load_font(self.fonts_dir, "Montserrat-800.ttf", 162)
        self._font_clue_outro = _load_font(self.fonts_dir, "Montserrat-800.ttf", 88)
        self._font_hook_muted = _load_font(self.fonts_dir, "Inter-500.ttf", 52)
        self._font_hook_accent = _load_font(self.fonts_dir, "Montserrat-800.ttf", 64)
        self._font_question = _load_font(self.fonts_dir, "Inter-600.ttf", 44)
        self._font_wait = _load_font(self.fonts_dir, "Inter-500.ttf", 30)
        self._font_answer = _load_font(self.fonts_dir, "Montserrat-700.ttf", 40)
        self._font_answer_sm = _load_font(self.fonts_dir, "Montserrat-700.ttf", 33)
        self._font_cta = _load_font(self.fonts_dir, "Montserrat-700.ttf", 28)
        self._font_brand = _load_font(self.fonts_dir, "Montserrat-700.ttf", 24)

        # Pre-render static supersampled assets for blazing-fast frame rendering
        self._logo_top = _make_circular_logo(self.logo_path, size=58, ring_color=CRIMSON)
        self._logo_bottom = _make_circular_logo(self.logo_path, size=40, ring_color=CRIMSON)
        self._clue_circle = _make_supersampled_circle(152, (*CIRCLE_FILL, 255))
        self._step_active_circle = _make_supersampled_circle(34, (*CRIMSON, 255))

    def _create_base_canvas(self, script: QuizReelScript, counter_text: str) -> Image.Image:
        img = Image.new("RGB", (REEL_WIDTH, REEL_HEIGHT), BG_CREAM)
        draw = ImageDraw.Draw(img)

        # Top header bar inside Instagram Reels safe zone (y = 290)
        img.paste(self._logo_top, (86, 261), self._logo_top)
        _draw_tracked_centered(
            draw,
            center_x=REEL_WIDTH / 2.0,
            center_y=290.0,
            text=script.header_title,
            font=self._font_header,
            fill=TEXT_MUTED,
            tracking=3.5,
        )
        if counter_text:
            draw.text(
                (994, 290), counter_text, font=self._font_counter, fill=TEXT_MUTED, anchor="rm"
            )

        # Subtle horizontal rule beneath stepper
        draw.line((110, 514, 970, 514), fill=DIVIDER_COLOR, width=2)

        # Bottom brand watermark safely above Reels caption overlay (y = 1495)
        handle_w = self._font_brand.getlength(script.instagram_handle)
        total_w = self._logo_bottom.width + 14 + handle_w
        start_x = int((REEL_WIDTH - total_w) / 2.0)
        img.paste(self._logo_bottom, (start_x, 1475), self._logo_bottom)
        draw.text(
            (start_x + self._logo_bottom.width + 14, 1495),
            script.instagram_handle,
            font=self._font_brand,
            fill=_blend_rgb(CRIMSON, BG_CREAM, 0.85),
            anchor="lm",
        )
        return img

    def _draw_stepper(
        self,
        img: Image.Image,
        *,
        active_pos: float,
        highlight_active: bool,
        total: int = 10,
    ) -> None:
        """Render horizontal sliding numbered stepper `1..10` centered on `active_pos`."""
        draw = ImageDraw.Draw(img)
        spacing = 118.0
        center_x = REEL_WIDTH / 2.0
        y = 436.0
        active_idx = round(active_pos)

        for num in range(1, total + 1):
            x = center_x + (num - active_pos) * spacing
            if x < 120 or x > 960:
                continue
            edge_dist = min(x - 120.0, 960.0 - x)
            fade = max(0.0, min(1.0, edge_dist / 130.0))

            if highlight_active and num == active_idx:
                r = self._step_active_circle.width // 2
                img.paste(
                    self._step_active_circle, (round(x) - r, round(y) - r), self._step_active_circle
                )
                draw.text((x, y), str(num), font=self._font_step, fill=WHITE, anchor="mm")
            else:
                col = _blend_rgb(TEXT_FAINT, BG_CREAM, fade)
                draw.text((x, y), str(num), font=self._font_step, fill=col, anchor="mm")

    @staticmethod
    def _static_hold_key(
        t_sec: float,
        tl: QuizReelTimeline,
    ) -> tuple[str, int] | None:
        """Identify zero-motion hold segments so identical frames reuse encoded RGB bytes."""
        if t_sec < tl.intro_end:
            return None
        if t_sec < tl.outro_start:
            for slot in tl.questions:
                if slot.start <= t_sec < slot.end:
                    if (slot.start + 0.42) < t_sec < (slot.countdown_start - 0.02):
                        return ("q_listen", slot.index)
                    if (slot.countdown_end + 0.36) < t_sec < slot.end:
                        return ("q_answer", slot.index)
                    return None
            return None
        if t_sec > (tl.outro_start + 0.50):
            return ("outro_hold", 0)
        return None

    def render_frame(
        self,
        script: QuizReelScript,
        t_sec: float,
        *,
        timeline: QuizReelTimeline | None = None,
    ) -> Image.Image:
        """Render a single deterministic 1080x1920 RGB frame at timestamp `t_sec`."""
        num_q = len(script.questions)
        tl = timeline or build_quiz_timeline(num_q)
        cx, cy = REEL_WIDTH // 2, 775

        # ---- PHASE 1: OPENING HOOK (0.0 .. tl.intro_end) ----
        if t_sec < tl.intro_end:
            img = self._create_base_canvas(script, counter_text=f"00/{num_q:02d}")
            # Center 1..7 symmetrically around x=540 so intro feels balanced and editorial
            self._draw_stepper(img, active_pos=4.0, highlight_active=False, total=num_q)

            # Central blush circle + orbiting crimson arc
            r = self._clue_circle.width // 2
            img.paste(self._clue_circle, (cx - r, cy - r), self._clue_circle)

            orbit_start = -90.0 + (t_sec / max(0.5, tl.intro_end)) * 540.0
            arc_img = _make_supersampled_arc(
                152, 9, orbit_start, orbit_start + 105.0, (*CRIMSON, 255)
            )
            ar = arc_img.width // 2
            img.paste(arc_img, (cx - ar, cy - ar), arc_img)

            # Kinetic letter shuffle for first 0.95s, then settle on '?' (crisp thumbnail)
            letters = [q.clue_letter for q in script.questions]
            draw = ImageDraw.Draw(img)
            center_glyph = letters[int(t_sec * 6.0) % len(letters)] if t_sec < 0.95 else "?"
            draw.text((cx, cy - 4), center_glyph, font=self._font_clue, fill=CRIMSON, anchor="mm")

            # Smooth hook text entrance
            ent = _ease_out_cubic(min(1.0, t_sec / 0.55))
            y_shift = (1.0 - ent) * 34.0
            draw.text(
                (cx, 1040 + y_shift),
                script.hook_line_muted,
                font=self._font_hook_muted,
                fill=_blend_rgb(TEXT_MUTED, BG_CREAM, ent),
                anchor="mm",
            )
            draw.text(
                (cx, 1122 + y_shift),
                script.hook_line_accent,
                font=self._font_hook_accent,
                fill=_blend_rgb(CRIMSON, BG_CREAM, ent),
                anchor="mm",
            )
            _draw_tracked_centered(
                draw,
                center_x=REEL_WIDTH / 2.0,
                center_y=1218.0 + y_shift,
                text=f"{num_q} SORU • SEN KAÇINI BİLDİN?",
                font=self._font_header,
                fill=_blend_rgb(TEXT_MUTED, BG_CREAM, ent * 0.85),
                tracking=2.4,
            )
            return img

        # ---- PHASE 2: 10 QUESTIONS (Voice Read -> 2.5s Countdown -> Spoken Answer) ----
        if t_sec < tl.outro_start:
            slot = tl.questions[-1]
            for candidate in tl.questions:
                if candidate.start <= t_sec < candidate.end:
                    slot = candidate
                    break
            q_idx = slot.index
            local_t = t_sec - slot.start
            item = script.questions[q_idx]

            counter_text = f"{q_idx + 1:02d}/{num_q:02d}"
            img = self._create_base_canvas(script, counter_text=counter_text)

            # Smoothly glide stepper from previous index to current index
            prev_pos = 1.0 if q_idx == 0 else float(q_idx)
            slide_p = _ease_out_cubic(min(1.0, local_t / 0.38))
            stepper_pos = prev_pos + ((q_idx + 1.0) - prev_pos) * slide_p
            self._draw_stepper(img, active_pos=stepper_pos, highlight_active=True, total=num_q)

            # Central clue circle + big Turkish uppercase first letter
            r = self._clue_circle.width // 2
            img.paste(self._clue_circle, (cx - r, cy - r), self._clue_circle)

            ent = _ease_out_cubic(min(1.0, local_t / 0.28))
            draw = ImageDraw.Draw(img)
            draw.text(
                (cx, cy - 4),
                item.clue_letter,
                font=self._font_clue,
                fill=_blend_rgb(CRIMSON, CIRCLE_FILL, ent),
                anchor="mm",
            )

            # Clockwise 360° crimson progress ring sweep AFTER narrator finishes reading question
            if t_sec >= slot.countdown_start:
                cd_span = max(0.1, slot.countdown_end - slot.countdown_start)
                sweep_raw = (t_sec - slot.countdown_start) / cd_span
                sweep = _ease_in_out_sine(min(1.0, sweep_raw))
                if sweep > 0.005:
                    end_deg = -90.0 + sweep * 360.0
                    arc_img = _make_supersampled_arc(152, 9, -90.0, end_deg, (*CRIMSON, 255))
                    ar = arc_img.width // 2
                    img.paste(arc_img, (cx - ar, cy - ar), arc_img)

            # Question lines
            lines = _wrap_text(item.question, self._font_question, max_width=780)
            line_h = 58
            q_y_start = 1005 + (1.0 - ent) * 24.0
            q_fill = _blend_rgb(TEXT_CHARCOAL, BG_CREAM, ent)
            for li, line in enumerate(lines[:3]):
                draw.text(
                    (cx, q_y_start + li * line_h),
                    line,
                    font=self._font_question,
                    fill=q_fill,
                    anchor="mm",
                )

            # Thinking cue ("Cevap birazdan") during countdown -> Answer pill reveal
            pill_y = int(q_y_start + max(2, len(lines)) * line_h + 76)
            if t_sec < slot.countdown_end:
                if t_sec >= slot.countdown_start:
                    wait_in = _ease_out_cubic(min(1.0, (t_sec - slot.countdown_start) / 0.28))
                    wait_out = 1.0 - max(0.0, (t_sec - (slot.countdown_end - 0.20)) / 0.20)
                    wait_alpha = min(wait_in, wait_out)
                    if wait_alpha > 0.02:
                        draw.text(
                            (cx, pill_y),
                            "Cevap birazdan",
                            font=self._font_wait,
                            fill=_blend_rgb(TEXT_MUTED, BG_CREAM, wait_alpha),
                            anchor="mm",
                        )
            else:
                rev = min(1.0, (t_sec - slot.countdown_end) / 0.30)
                scale = 0.86 + 0.14 * _ease_out_back(rev)
                alpha = _ease_out_cubic(rev)
                ans_font = self._font_answer if len(item.answer) <= 22 else self._font_answer_sm
                ans_w = int(ans_font.getlength(item.answer))
                pill_w = max(290, min(840, int((ans_w + 104) * scale)))
                pill_h = max(72, int(92 * scale))
                pill_img = _make_supersampled_pill(
                    pill_w,
                    pill_h,
                    (*CRIMSON, int(255 * alpha)),
                )
                img.paste(
                    pill_img,
                    (cx - pill_w // 2, pill_y - pill_h // 2),
                    pill_img,
                )
                draw = ImageDraw.Draw(img)
                draw.text(
                    (cx, pill_y - 1),
                    item.answer,
                    font=ans_font,
                    fill=_blend_rgb(WHITE, CRIMSON, alpha),
                    anchor="mm",
                )
            return img

        # ---- PHASE 3: OUTRO ENGAGEMENT CTA ----
        outro_t = t_sec - tl.outro_start
        img = self._create_base_canvas(script, counter_text=f"{num_q:02d}/{num_q:02d}")
        self._draw_stepper(img, active_pos=float(num_q), highlight_active=True, total=num_q)

        r = self._clue_circle.width // 2
        img.paste(self._clue_circle, (cx - r, cy - r), self._clue_circle)
        full_ring = _make_supersampled_arc(152, 9, 0.0, 360.0, (*CRIMSON, 255))
        ar = full_ring.width // 2
        img.paste(full_ring, (cx - ar, cy - ar), full_ring)

        ent = _ease_out_cubic(min(1.0, outro_t / 0.45))
        draw = ImageDraw.Draw(img)
        draw.text(
            (cx, cy - 4),
            f"{num_q}/{num_q}",
            font=self._font_clue_outro,
            fill=_blend_rgb(CRIMSON, CIRCLE_FILL, ent),
            anchor="mm",
        )
        draw.text(
            (cx, 1040 + (1.0 - ent) * 26.0),
            script.outro_headline,
            font=self._font_hook_accent,
            fill=_blend_rgb(TEXT_CHARCOAL, BG_CREAM, ent),
            anchor="mm",
        )

        # CTA burgundy pill
        cta_w = min(880, int(self._font_cta.getlength(script.outro_cta)) + 96)
        cta_h = 84
        cta_pill = _make_supersampled_pill(cta_w, cta_h, (*CRIMSON, int(255 * ent)))
        cta_y = int(1165 + (1.0 - ent) * 26.0)
        img.paste(cta_pill, (cx - cta_w // 2, cta_y - cta_h // 2), cta_pill)
        draw = ImageDraw.Draw(img)
        draw.text(
            (cx, cta_y - 1),
            script.outro_cta,
            font=self._font_cta,
            fill=WHITE,
            anchor="mm",
        )
        return img

    def render_reel(
        self,
        script: QuizReelScript,
        output_mp4: Path,
        *,
        cover_jpg_path: Path | None = None,
        voiceover: QuizVoiceoverTrack | None = None,
    ) -> RenderedQuizReel:
        """Render complete 1080x1920 30fps H.264/AAC Meta-compliant MP4 + 4:5 cover JPEG."""
        num_q = len(script.questions)
        tl = build_quiz_timeline(num_q, voiceover)
        total_duration = tl.total_duration
        total_frames = round(total_duration * self.fps)

        output_mp4.parent.mkdir(parents=True, exist_ok=True)
        resolved_cover = cover_jpg_path or output_mp4.with_name(f"{output_mp4.stem}_cover.jpg")

        # Crisp 4:5 (1080x1350) crop of hook (t=1.2s) preserving both header & handle
        hook_frame = self.render_frame(script, min(1.2, tl.intro_end * 0.5), timeline=tl)
        crop_top = 215
        hook_crop = hook_frame.crop((0, crop_top, REEL_WIDTH, crop_top + 1350))
        hook_crop.save(resolved_cover, format="JPEG", quality=94, optimize=True)

        with tempfile.TemporaryDirectory(prefix="quiz_reel_") as tmp_dir:
            wav_path = Path(tmp_dir) / "audio.wav"
            synthesize_quiz_audio_wav(
                wav_path,
                num_questions=num_q,
                total_duration=total_duration,
                timeline=tl,
                voiceover=voiceover,
            )

            cmd = [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-vcodec",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{REEL_WIDTH}x{REEL_HEIGHT}",
                "-r",
                str(self.fps),
                "-i",
                "pipe:0",
                "-i",
                str(wav_path),
                "-c:v",
                "libx264",
                "-profile:v",
                "main",
                "-level:v",
                "4.0",
                "-pix_fmt",
                "yuv420p",
                "-preset",
                "fast",
                "-crf",
                "20",
                "-r",
                str(self.fps),
                "-g",
                str(self.fps * 2),
                "-keyint_min",
                str(self.fps * 2),
                "-sc_threshold",
                "0",
                "-maxrate",
                "8M",
                "-bufsize",
                "16M",
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                "-ar",
                str(AUDIO_SAMPLE_RATE),
                "-ac",
                "2",
                "-movflags",
                "+faststart",
                "-shortest",
                str(output_mp4),
            ]

            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            assert proc.stdin is not None
            last_static_key: tuple[str, int] | None = None
            cached_bytes: bytes | None = None
            try:
                for frame_idx in range(total_frames):
                    ts = frame_idx / self.fps
                    static_key = self._static_hold_key(ts, tl)
                    if static_key is not None and static_key == last_static_key and cached_bytes:
                        proc.stdin.write(cached_bytes)
                        continue
                    frame_bytes = self.render_frame(script, ts, timeline=tl).tobytes()
                    proc.stdin.write(frame_bytes)
                    if static_key is not None:
                        last_static_key = static_key
                        cached_bytes = frame_bytes
                    else:
                        last_static_key = None
                        cached_bytes = None
            finally:
                proc.stdin.close()

            stderr_bytes = proc.stderr.read() if proc.stderr is not None else b""
            rc = proc.wait()
            if rc != 0:
                err_msg = stderr_bytes.decode("utf-8", errors="replace").strip()
                msg = f"FFmpeg failed encoding Quiz Reel (rc={rc}): {err_msg}"
                raise RuntimeError(msg)

        voice_engine = voiceover.engine_name if voiceover is not None else "silent"
        logger.info(
            "renderer.quiz_reel_rendered",
            topic=script.topic_key,
            voice_engine=voice_engine,
            path=str(output_mp4),
            frames=total_frames,
            duration_s=round(total_duration, 1),
            size_kb=round(output_mp4.stat().st_size / 1024, 1),
        )
        return RenderedQuizReel(
            video_path=output_mp4,
            cover_jpg_path=resolved_cover,
            duration_seconds=total_duration,
            frame_count=total_frames,
            voice_engine=voice_engine,
        )
