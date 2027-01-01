from PIL import Image

from src.detector import MODEL_REGISTRY, load_detector


def run_checks() -> None:
    sample_a = Image.new("RGB", (224, 224), color=(140, 120, 110))
    sample_b = Image.new("RGB", (224, 224), color=(60, 80, 100))

    for display_name, model_id in MODEL_REGISTRY.items():
        detector = load_detector(model_id)
        single = detector.predict(sample_a)
        assert single.label in ("Real", "Fake")
        assert 0.0 <= single.real_prob <= 1.0
        assert 0.0 <= single.fake_prob <= 1.0
        assert abs((single.real_prob + single.fake_prob) - 1.0) < 0.01

        batch = detector.predict_batch([sample_a, sample_b], batch_size=2)
        assert len(batch) == 2
        assert detector.predict_batch([]) == []

        print(
            f"{display_name}: label={single.label}, "
            f"real={single.real_prob:.4f}, fake={single.fake_prob:.4f}"
        )

    print("All DeepfakeDetector checks passed!")


if __name__ == "__main__":
    run_checks()
