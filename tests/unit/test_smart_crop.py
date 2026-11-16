"""Unit tests for OpenCVSmartCropper saliency, clamping, and UTF-8 Turkish paths."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from newsroom.infrastructure.vision import OpenCVSmartCropper


def test_saliency_tracks_right_side_subject_instead_of_center(tmp_path: Path) -> None:
    # Create a 1600x900 horizontal canvas that is flat dark on the left,
    # with a high-contrast checkerboard subject near x=1380 on the right.
    canvas = np.zeros((900, 1600, 3), dtype=np.uint8)
    for row in range(250, 650, 25):
        for col in range(1260, 1520, 25):
            if ((row + col) // 25) % 2 == 0:
                canvas[row : row + 25, col : col + 25] = (0, 215, 255)

    src = tmp_path / "şahinbey_olay_yeri.jpg"
    out = tmp_path / "kırpılmış_dikey_4x5.jpg"
    ok, buf = cv2.imencode(".jpg", canvas)
    assert ok
    src.write_bytes(buf.tobytes())

    cropper = OpenCVSmartCropper()
    result = cropper.crop_to_size(src, out, target_width=1080, target_height=1350)

    assert result.strategy == "saliency"
    assert result.focus_x > 1200
    # Crop box (width 720 for 4:5 out of height 900) must shift to the right side!
    x0, y0, cw, ch = result.crop_box
    assert (cw, ch) == (720, 900)
    assert y0 == 0
    assert x0 == 1600 - 720

    # Output image must have exact 1080x1350 dimensions
    decoded = cv2.imdecode(np.frombuffer(out.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None
    assert decoded.shape[:2] == (1350, 1080)


def test_uniform_blank_image_falls_back_to_center_crop(tmp_path: Path) -> None:
    blank = np.full((600, 1000, 3), 42, dtype=np.uint8)
    src = tmp_path / "blank.png"
    out = tmp_path / "inset_1x1.jpg"
    ok, buf = cv2.imencode(".png", blank)
    assert ok
    src.write_bytes(buf.tobytes())

    cropper = OpenCVSmartCropper()
    result = cropper.crop_to_size(src, out, target_width=500, target_height=500)

    assert result.strategy == "center"
    assert result.crop_box == (200, 0, 600, 600)


def test_face_priority_overrides_background_saliency(tmp_path: Path) -> None:
    # Busy saliency on the right, but primary detected face on the far left (x=120)
    canvas = np.zeros((900, 1600, 3), dtype=np.uint8)
    canvas[100:800, 1300:1550] = 255
    src = tmp_path / "press_conference.jpg"
    out = tmp_path / "speaker_inset.jpg"
    ok, buf = cv2.imencode(".jpg", canvas)
    assert ok
    src.write_bytes(buf.tobytes())

    cropper = OpenCVSmartCropper(face_detector=lambda _img: [(100, 200, 180, 180)])
    result = cropper.crop_to_size(src, out, target_width=500, target_height=500)

    assert result.strategy == "face"
    assert result.focus_x == 190
    assert result.crop_box == (0, 0, 900, 900)


def test_missing_or_corrupt_image_raises(tmp_path: Path) -> None:
    cropper = OpenCVSmartCropper()
    with pytest.raises(FileNotFoundError):
        cropper.crop_to_size(tmp_path / "missing.jpg", tmp_path / "out.jpg")

    corrupt = tmp_path / "corrupt.jpg"
    corrupt.write_bytes(b"not-an-image")
    with pytest.raises(ValueError, match="Failed to decode"):
        cropper.crop_to_size(corrupt, tmp_path / "out.jpg")
