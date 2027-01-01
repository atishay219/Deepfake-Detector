from dataclasses import dataclass

from PIL import Image
import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification


MODEL_REGISTRY: dict[str, str] = {
    "ViT Deepfake Detector (dima806)": "dima806/deepfake_vs_real_image_detection",
    "Deep-Fake-Detector-v2 (prithivMLmods)": "prithivMLmods/Deep-Fake-Detector-v2-Model",
}

DEFAULT_MODEL_ID = "dima806/deepfake_vs_real_image_detection"

_FAKE_TOKENS = ("fake", "deepfake", "ai", "manipulated", "synthetic")
_REAL_TOKENS = ("real", "realism", "authentic", "original", "human")


@dataclass
class PredictionResult:
    label: str
    confidence: float
    fake_prob: float
    real_prob: float
    model_id: str


class DeepfakeDetector:
    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        device: str | None = None,
    ) -> None:
        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModelForImageClassification.from_pretrained(model_id).to(self.device)
        self.model.eval()
        self._real_idx, self._fake_idx = self._resolve_label_indices()

    def _resolve_label_indices(self) -> tuple[int, int]:
        id2label = getattr(self.model.config, "id2label", {}) or {}
        real_idx = None
        fake_idx = None

        for idx, raw_name in id2label.items():
            name = str(raw_name).strip().lower()
            if any(token in name for token in _FAKE_TOKENS):
                fake_idx = int(idx)
            elif any(token in name for token in _REAL_TOKENS):
                real_idx = int(idx)

        if real_idx is None or fake_idx is None:
            if len(id2label) == 2:
                real_idx = 0 if real_idx is None else real_idx
                fake_idx = 1 if fake_idx is None else fake_idx
            else:
                raise ValueError(f"Unsupported id2label mapping for {self.model_id}: {id2label}")

        return real_idx, fake_idx

    def predict(self, image: Image.Image) -> PredictionResult:
        results = self.predict_batch([image], batch_size=1)
        return results[0]

    def predict_batch(
        self,
        images: list[Image.Image],
        batch_size: int = 16,
    ) -> list[PredictionResult]:
        if not images:
            return []

        rgb_images = [img.convert("RGB") for img in images]
        predictions: list[PredictionResult] = []

        with torch.inference_mode():
            for start in range(0, len(rgb_images), batch_size):
                chunk = rgb_images[start : start + batch_size]
                inputs = self.processor(images=chunk, return_tensors="pt")
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                logits = self.model(**inputs).logits
                probs = torch.softmax(logits, dim=-1).cpu()

                for row in probs:
                    real_prob = float(row[self._real_idx].item())
                    fake_prob = float(row[self._fake_idx].item())
                    if fake_prob >= real_prob:
                        label = "Fake"
                        confidence = fake_prob
                    else:
                        label = "Real"
                        confidence = real_prob
                    predictions.append(
                        PredictionResult(
                            label=label,
                            confidence=round(confidence, 4),
                            fake_prob=round(fake_prob, 4),
                            real_prob=round(real_prob, 4),
                            model_id=self.model_id,
                        )
                    )

        return predictions


def load_detector(
    model_id: str = DEFAULT_MODEL_ID,
    device: str | None = None,
) -> DeepfakeDetector:
    return DeepfakeDetector(model_id=model_id, device=device)
