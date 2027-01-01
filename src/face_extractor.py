from dataclasses import dataclass
from pathlib import Path
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np
from PIL import Image, ImageDraw


MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
)
DEFAULT_CACHE_PATH = Path.home() / ".cache" / "deepfake_detector" / "blaze_face_short_range.tflite"


@dataclass
class ExtractedFace:
    image: Image.Image
    bbox: tuple[int, int, int, int]
    confidence: float


@dataclass
class SampledFrame:
    frame_index: int
    timestamp_sec: float
    image: Image.Image
    faces: list[ExtractedFace]


class FaceExtractor:
    def __init__(
        self,
        min_confidence: float = 0.5,
        padding_ratio: float = 0.25,
        model_path: str | Path | None = None,
    ) -> None:
        self.min_confidence = min_confidence
        self.padding_ratio = padding_ratio
        self._detector = None
        self._haar_cascade = None
        self._init_detector(model_path)

    def _ensure_model(self, model_path: str | Path | None) -> Path:
        target = Path(model_path) if model_path is not None else DEFAULT_CACHE_PATH
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(MODEL_URL, target)
        return target

    def _init_detector(self, model_path: str | Path | None) -> None:
        try:
            resolved_path = self._ensure_model(model_path)
            base_options = mp_python.BaseOptions(model_asset_path=str(resolved_path))
            options = mp_vision.FaceDetectorOptions(
                base_options=base_options,
                min_detection_confidence=self.min_confidence,
            )
            self._detector = mp_vision.FaceDetector.create_from_options(options)
        except Exception:
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            self._haar_cascade = cv2.CascadeClassifier(cascade_path)

    def _expand_and_clamp_bbox(
        self,
        x: int,
        y: int,
        w: int,
        h: int,
        img_w: int,
        img_h: int,
    ) -> tuple[int, int, int, int] | None:
        if w <= 0 or h <= 0:
            return None
        pad_x = int(w * self.padding_ratio)
        pad_y = int(h * self.padding_ratio)
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(img_w, x + w + pad_x)
        y2 = min(img_h, y + h + pad_y)
        if x2 <= x1 or y2 <= y1:
            return None
        return (x1, y1, x2, y2)

    def detect_faces(self, image: Image.Image) -> list[ExtractedFace]:
        rgb_image = image.convert("RGB")
        img_w, img_h = rgb_image.size
        np_rgb = np.asarray(rgb_image)
        faces: list[ExtractedFace] = []

        if self._detector is not None:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np_rgb)
            result = self._detector.detect(mp_image)
            for detection in result.detections:
                box = detection.bounding_box
                clamped = self._expand_and_clamp_bbox(
                    box.origin_x,
                    box.origin_y,
                    box.width,
                    box.height,
                    img_w,
                    img_h,
                )
                if clamped is None:
                    continue
                score = (
                    float(detection.categories[0].score)
                    if detection.categories
                    else self.min_confidence
                )
                cropped = rgb_image.crop(clamped)
                faces.append(ExtractedFace(image=cropped, bbox=clamped, confidence=score))
        elif self._haar_cascade is not None:
            gray = cv2.cvtColor(np_rgb, cv2.COLOR_RGB2GRAY)
            rects = self._haar_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(30, 30),
            )
            for (x, y, w, h) in rects:
                clamped = self._expand_and_clamp_bbox(int(x), int(y), int(w), int(h), img_w, img_h)
                if clamped is None:
                    continue
                cropped = rgb_image.crop(clamped)
                faces.append(ExtractedFace(image=cropped, bbox=clamped, confidence=1.0))

        faces.sort(key=lambda f: f.confidence, reverse=True)
        return faces

    def annotate_image(
        self,
        image: Image.Image,
        faces: list[ExtractedFace],
        color: tuple[int, int, int] = (0, 220, 120),
        width: int = 3,
    ) -> Image.Image:
        annotated = image.convert("RGB").copy()
        draw = ImageDraw.Draw(annotated)
        for face in faces:
            draw.rectangle(face.bbox, outline=color, width=width)
        return annotated

    def extract_video_frames(
        self,
        video_path: str | Path,
        num_frames: int = 16,
    ) -> tuple[list[SampledFrame], dict]:
        path_str = str(video_path)
        cap = cv2.VideoCapture(path_str)
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {path_str}")

        sampled: list[SampledFrame] = []
        try:
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = float(cap.get(cv2.CAP_PROP_FPS)) or 0.0
            if total_frames <= 0:
                raise ValueError(f"Video contains no readable frames: {path_str}")

            count = max(1, min(num_frames, total_frames))
            indices = np.linspace(0, total_frames - 1, num=count, dtype=int)
            unique_indices = sorted(set(int(i) for i in indices))

            for idx in unique_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frame_bgr = cap.read()
                if not ok or frame_bgr is None:
                    continue
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                pil_frame = Image.fromarray(frame_rgb)
                faces = self.detect_faces(pil_frame)
                timestamp_sec = round(idx / fps, 3) if fps > 0 else 0.0
                sampled.append(
                    SampledFrame(
                        frame_index=idx,
                        timestamp_sec=timestamp_sec,
                        image=pil_frame,
                        faces=faces,
                    )
                )

            duration_sec = round(total_frames / fps, 2) if fps > 0 else 0.0
            metadata = {
                "total_frames": total_frames,
                "fps": round(fps, 2),
                "duration_sec": duration_sec,
                "sampled_count": len(sampled),
                "frames_with_faces": sum(1 for f in sampled if f.faces),
            }
            return sampled, metadata
        finally:
            cap.release()

    def close(self) -> None:
        if self._detector is not None:
            self._detector.close()
            self._detector = None

    def __enter__(self) -> "FaceExtractor":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
