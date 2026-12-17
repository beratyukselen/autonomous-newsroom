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

# Choreography timeline (seconds)
INTRO_DURATION = 2.8
QUESTION_DURATION = 3.8
COUNTDOWN_START = 0.30
COUNTDOWN_END = 2.55
OUTRO_DURATION = 3.0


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
) -> Path:
    """Synthesize clean copyright-free stereo 48kHz audio (ambient pad + ticks + answer chimes)."""
    dur = total_duration or (INTRO_DURATION + num_questions * QUESTION_DURATION + OUTRO_DURATION)
    n_samples = int(dur * AUDIO_SAMPLE_RATE)
    t = np.arange(n_samples, dtype=np.float32) / AUDIO_SAMPLE_RATE
    mix = np.zeros(n_samples, dtype=np.float32)

    # 1. Subtle warm editorial ambient chord bed (A minor9 / F maj7 / C maj7 / G6 cycling)
    chords = [
        (220.00, 261.63, 329.63, 392.00),  # Am7
        (174.61, 220.00, 261.63, 329.63),  # Fmaj7
        (130.81, 196.00, 261.63, 329.63),  # Cmaj
        (196.00, 246.94, 293.66, 392.00),  # G
    ]
    chord_len = 4.0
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
        mix[start_s:end_s] += 0.022 * env * chord_sig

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
        mix[s0:s1] += amp * env * wave_sig

    # 2. Opening soft chime
    _add_tone(0.15, 523.25, 0.45, 0.14, 7.0)  # C5
    _add_tone(0.28, 659.25, 0.55, 0.14, 6.0)  # E5

    # 3. Per-question soft ticks + warm answer reveal marimba chime
    for q_idx in range(num_questions):
        q_base = INTRO_DURATION + q_idx * QUESTION_DURATION
        # Three gentle countdown wood-ticks
        for tick_offset, freq in ((0.65, 880.0), (1.35, 880.0), (2.05, 1046.5)):
            _add_tone(q_base + tick_offset, freq, 0.06, 0.09, 55.0)
        # Answer reveal warm two-note chime
        reveal_t = q_base + COUNTDOWN_END
        _add_tone(reveal_t, 587.33, 0.35, 0.18, 9.0)  # D5
        _add_tone(reveal_t + 0.08, 880.00, 0.50, 0.18, 7.0)  # A5

    # 4. Closing celebratory triad
    outro_t = INTRO_DURATION + num_questions * QUESTION_DURATION + 0.10
    for step, freq in enumerate((523.25, 659.25, 783.99, 1046.50)):
        _add_tone(outro_t + step * 0.07, freq, 1.1, 0.13, 3.5)

    # Gentle fade-out on final 0.5s & soft-clip normalize to prevent distortion
    fade_n = min(n_samples, int(0.5 * AUDIO_SAMPLE_RATE))
    if fade_n > 0:
        mix[-fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)

    normalized = np.tanh(mix * 1.1) * 0.82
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

    def render_frame(self, script: QuizReelScript, t_sec: float) -> Image.Image:
        """Render a single deterministic 1080x1920 RGB frame at timestamp `t_sec`."""
        num_q = len(script.questions)
        q_total_dur = num_q * QUESTION_DURATION
        cx, cy = REEL_WIDTH // 2, 775

        # ---- PHASE 1: OPENING HOOK (0.0 .. INTRO_DURATION) ----
        if t_sec < INTRO_DURATION:
            img = self._create_base_canvas(script, counter_text=f"00/{num_q:02d}")
            # Center 1..7 symmetrically around x=540 so intro feels balanced and editorial
            self._draw_stepper(img, active_pos=4.0, highlight_active=False, total=num_q)

            # Central blush circle + orbiting crimson arc
            r = self._clue_circle.width // 2
            img.paste(self._clue_circle, (cx - r, cy - r), self._clue_circle)

            orbit_start = -90.0 + (t_sec / INTRO_DURATION) * 540.0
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

        # ---- PHASE 2: 10 QUESTIONS ----
        q_elapsed = t_sec - INTRO_DURATION
        if q_elapsed < q_total_dur:
            q_idx = min(num_q - 1, int(q_elapsed // QUESTION_DURATION))
            local_t = q_elapsed - q_idx * QUESTION_DURATION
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

            # Clockwise 360° crimson progress ring sweep
            if local_t >= COUNTDOWN_START:
                sweep_raw = (local_t - COUNTDOWN_START) / (COUNTDOWN_END - COUNTDOWN_START)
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

            # Thinking cue ("Cevap birazdan") vs Answer pill reveal
            pill_y = int(q_y_start + max(2, len(lines)) * line_h + 76)
            if local_t < COUNTDOWN_END:
                wait_in = _ease_out_cubic(min(1.0, max(0.0, (local_t - 0.35) / 0.30)))
                wait_out = 1.0 - max(0.0, (local_t - (COUNTDOWN_END - 0.22)) / 0.22)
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
                rev = min(1.0, (local_t - COUNTDOWN_END) / 0.30)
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
        outro_t = q_elapsed - q_total_dur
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
    ) -> RenderedQuizReel:
        """Render complete 1080x1920 30fps H.264/AAC Meta-compliant MP4 + 4:5 cover JPEG."""
        num_q = len(script.questions)
        total_duration = INTRO_DURATION + num_q * QUESTION_DURATION + OUTRO_DURATION
        total_frames = round(total_duration * self.fps)

        output_mp4.parent.mkdir(parents=True, exist_ok=True)
        resolved_cover = cover_jpg_path or output_mp4.with_name(f"{output_mp4.stem}_cover.jpg")

        # Crisp 4:5 (1080x1350) crop of hook (t=1.2s) preserving both header & handle
        hook_frame = self.render_frame(script, 1.2)
        crop_top = 215
        hook_crop = hook_frame.crop((0, crop_top, REEL_WIDTH, crop_top + 1350))
        hook_crop.save(resolved_cover, format="JPEG", quality=94, optimize=True)

        with tempfile.TemporaryDirectory(prefix="quiz_reel_") as tmp_dir:
            wav_path = Path(tmp_dir) / "audio.wav"
            synthesize_quiz_audio_wav(
                wav_path,
                num_questions=num_q,
                total_duration=total_duration,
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
            try:
                for frame_idx in range(total_frames):
                    frame_img = self.render_frame(script, frame_idx / self.fps)
                    proc.stdin.write(frame_img.tobytes())
            finally:
                proc.stdin.close()

            stderr_bytes = proc.stderr.read() if proc.stderr is not None else b""
            rc = proc.wait()
            if rc != 0:
                err_msg = stderr_bytes.decode("utf-8", errors="replace").strip()
                msg = f"FFmpeg failed encoding Quiz Reel (rc={rc}): {err_msg}"
                raise RuntimeError(msg)

        logger.info(
            "renderer.quiz_reel_rendered",
            topic=script.topic_key,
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
        )
