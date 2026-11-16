"""OpenCV face-first, saliency-fallback smart auto-cropper for news photography."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt

from newsroom.domain.interfaces.vision import CropResult, FocusStrategy

UInt8Array = npt.NDArray[np.uint8]
FaceBox = tuple[int, int, int, int]  # (x, y, width, height)
FaceDetectorFn = Callable[[UInt8Array], list[FaceBox]]


class OpenCVSmartCropper:
    """Crops horizontal news photos into 4:5 portrait or 1:1 inset frames cleanly."""

    def __init__(
        self,
        jpeg_quality: int = 94,
        yunet_model_path: Path | None = None,
        face_detector: FaceDetectorFn | None = None,
    ) -> None:
        self.jpeg_quality = jpeg_quality
        self._custom_face_detector = face_detector
        self._yunet: Any = None
        if yunet_model_path is not None and yunet_model_path.exists():
            self._yunet = cv2.FaceDetectorYN.create(
                str(yunet_model_path), "", (320, 320), 0.75, 0.3, 5000
            )

    @staticmethod
    def _read_image_utf8(path: Path) -> UInt8Array:
        """Read image bytes via pathlib so Turkish UTF-8 filenames work on every OS."""
        if not path.exists():
            msg = f"Image file not found: {path}"
            raise FileNotFoundError(msg)
        raw_bytes = np.frombuffer(path.read_bytes(), dtype=np.uint8)
        decoded = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
        if decoded is None:
            msg = f"Failed to decode image file: {path}"
            raise ValueError(msg)
        return np.asarray(decoded, dtype=np.uint8)

    @staticmethod
    def _write_image_utf8(image: UInt8Array, output_path: Path, quality: int) -> None:
        """Encode and write image via pathlib for full UTF-8 path compatibility."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        ext = output_path.suffix.lower() or ".jpg"
        params = [int(cv2.IMWRITE_JPEG_QUALITY), quality] if ext in {".jpg", ".jpeg"} else []
        ok, encoded = cv2.imencode(ext, image, params)
        if not ok:
            msg = f"Failed to encode cropped image to {ext}"
            raise ValueError(msg)
        output_path.write_bytes(encoded.tobytes())

    def _detect_faces(self, bgr_image: UInt8Array) -> list[FaceBox]:
        """Run configured YuNet ONNX or custom (e.g. YOLO) face detector."""
        if self._custom_face_detector is not None:
            return self._custom_face_detector(bgr_image)

        if self._yunet is not None:
            img_h, img_w = bgr_image.shape[:2]
            self._yunet.setInputSize((img_w, img_h))
            _, raw_faces = self._yunet.detect(bgr_image)
            if raw_faces is None:
                return []
            return [(int(row[0]), int(row[1]), int(row[2]), int(row[3])) for row in raw_faces]

        return []

    def _detect_face_focus(self, bgr_image: UInt8Array) -> tuple[int, int] | None:
        """Return area-weighted centroid of detected faces, nudged upward for headroom."""
        faces = self._detect_faces(bgr_image)
        if not faces:
            return None

        total_weight = 0.0
        weighted_x = 0.0
        weighted_y = 0.0
        for x, y, w, h in faces:
            area = float(max(1, w * h))
            cx = float(x) + float(w) * 0.5
            cy = max(0.0, float(y) + float(h) * 0.42)
            weighted_x += cx * area
            weighted_y += cy * area
            total_weight += area

        return round(weighted_x / total_weight), round(weighted_y / total_weight)

    @staticmethod
    def _detect_saliency_focus(gray: UInt8Array) -> tuple[int, int] | None:
        """Find focal peak of Sobel gradient magnitude energy when no face is detected."""
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        grad_x = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
        magnitude = cv2.magnitude(grad_x, grad_y)

        max_energy = float(np.max(magnitude))
        if max_energy < 1e-3:
            return None

        img_h, img_w = gray.shape[:2]
        ksize = max(15, (min(img_h, img_w) // 6) | 1)
        density = cv2.GaussianBlur(magnitude, (ksize, ksize), 0)
        _, max_val, _, max_loc = cv2.minMaxLoc(density)
        if max_val < 1.0:
            return None
        return int(max_loc[0]), int(max_loc[1])

    def find_focal_point(self, image: UInt8Array) -> tuple[int, int, FocusStrategy]:
        """Determine (focus_x, focus_y, strategy) using face-first, saliency-second pipeline."""
        img_h, img_w = image.shape[:2]

        face_pt = self._detect_face_focus(image)
        if face_pt is not None:
            return face_pt[0], face_pt[1], "face"

        gray = np.asarray(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), dtype=np.uint8)
        sal_pt = self._detect_saliency_focus(gray)
        if sal_pt is not None:
            return sal_pt[0], sal_pt[1], "saliency"

        return img_w // 2, img_h // 2, "center"

    @staticmethod
    def compute_crop_box(
        img_w: int,
        img_h: int,
        target_w: int,
        target_h: int,
        focus_x: int,
        focus_y: int,
    ) -> tuple[int, int, int, int]:
        """Calculate largest aspect-matched crop box clamped inside image boundaries."""
        if target_w <= 0 or target_h <= 0:
            msg = "target_w and target_h must be positive integers"
            raise ValueError(msg)

        target_ratio = target_w / target_h
        src_ratio = img_w / img_h

        if src_ratio > target_ratio:
            crop_h = img_h
            crop_w = max(1, round(crop_h * target_ratio))
        else:
            crop_w = img_w
            crop_h = max(1, round(crop_w / target_ratio))

        x0 = max(0, min(img_w - crop_w, focus_x - crop_w // 2))
        y0 = max(0, min(img_h - crop_h, focus_y - crop_h // 2))
        return x0, y0, crop_w, crop_h

    def crop_to_size(
        self,
        source_path: Path,
        output_path: Path,
        target_width: int = 1080,
        target_height: int = 1350,
    ) -> CropResult:
        """Detect primary subject, crop to target aspect ratio, and resize cleanly."""
        image = self._read_image_utf8(source_path)
        img_h, img_w = image.shape[:2]
        fx, fy, strategy = self.find_focal_point(image)

        x0, y0, cw, ch = self.compute_crop_box(
            img_w=img_w,
            img_h=img_h,
            target_w=target_width,
            target_h=target_height,
            focus_x=fx,
            focus_y=fy,
        )
        cropped = image[y0 : y0 + ch, x0 : x0 + cw]
        resized = np.asarray(
            cv2.resize(
                cropped,
                (target_width, target_height),
                interpolation=cv2.INTER_LANCZOS4,
            ),
            dtype=np.uint8,
        )
        self._write_image_utf8(resized, output_path, self.jpeg_quality)

        return CropResult(
            output_path=output_path,
            focus_x=fx,
            focus_y=fy,
            strategy=strategy,
            crop_box=(x0, y0, cw, ch),
        )
