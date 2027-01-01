from pathlib import Path
import tempfile

import cv2
import numpy as np
from PIL import Image

from src.face_extractor import FaceExtractor


def run_checks() -> None:
    with FaceExtractor(min_confidence=0.5, padding_ratio=0.25) as extractor:
        detector_mode = "mediapipe" if extractor._detector is not None else "haar_fallback"
        print("Detector mode:", detector_mode)

        blank = Image.new("RGB", (256, 256), color=(120, 120, 120))
        blank_faces = extractor.detect_faces(blank)
        assert blank_faces == [], f"Expected 0 faces on blank image, got {len(blank_faces)}"

        annotated = extractor.annotate_image(blank, blank_faces)
        assert annotated.size == (256, 256)

        with tempfile.TemporaryDirectory() as tmpdir:
            video_path = Path(tmpdir) / "sample.mp4"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(video_path), fourcc, 10.0, (320, 240))
            for i in range(20):
                frame = np.full((240, 320, 3), fill_value=(i * 10) % 255, dtype=np.uint8)
                writer.write(frame)
            writer.release()

            frames, meta = extractor.extract_video_frames(video_path, num_frames=8)
            assert len(frames) == 8, f"Expected 8 sampled frames, got {len(frames)}"
            assert meta["total_frames"] == 20
            assert meta["sampled_count"] == 8
            print("Video metadata:", meta)

        try:
            extractor.extract_video_frames("nonexistent_video_file.mp4", num_frames=4)
            raise AssertionError("Expected ValueError for missing video")
        except ValueError:
            pass

    print("All FaceExtractor checks passed!")


if __name__ == "__main__":
    run_checks()
