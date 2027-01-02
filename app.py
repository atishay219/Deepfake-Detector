from PIL import Image, ImageOps
import streamlit as st

from src.detector import MODEL_REGISTRY, DeepfakeDetector, load_detector
from src.face_extractor import FaceExtractor


st.set_page_config(
    page_title="Deepfake Detector",
    page_icon="🕵️",
    layout="wide",
)


@st.cache_resource
def get_face_extractor(min_confidence: float, padding_ratio: float) -> FaceExtractor:
    return FaceExtractor(min_confidence=min_confidence, padding_ratio=padding_ratio)


@st.cache_resource
def get_detector(model_id: str) -> DeepfakeDetector:
    return load_detector(model_id=model_id)


def main() -> None:
    st.title("Deepfake Detection (Image & Video Analyzer)")
    st.caption("Upload an image to detect faces and inspect deepfake classification readiness.")

    with st.sidebar:
        st.header("Settings")
        selected_model_name = st.selectbox(
            "Classification Model",
            options=list(MODEL_REGISTRY.keys()),
            index=0,
        )
        selected_model_id = MODEL_REGISTRY[selected_model_name]
        min_confidence = st.slider(
            "Face Detection Confidence",
            min_value=0.30,
            max_value=0.90,
            value=0.50,
            step=0.05,
        )
        padding_ratio = st.slider(
            "Face Crop Padding",
            min_value=0.00,
            max_value=0.50,
            value=0.25,
            step=0.05,
        )

    get_detector(selected_model_id)
    extractor = get_face_extractor(min_confidence, padding_ratio)

    uploaded_file = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png", "webp"],
    )

    if uploaded_file is None:
        st.info("Select a JPG, JPEG, PNG, or WEBP image above to begin.")
        return

    image = ImageOps.exif_transpose(Image.open(uploaded_file)).convert("RGB")
    faces = extractor.detect_faces(image)
    annotated = extractor.annotate_image(image, faces)

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Original Image")
        st.image(image, use_container_width=True)

    with col_right:
        st.subheader(f"Detected Faces ({len(faces)})")
        st.image(annotated, use_container_width=True)


if __name__ == "__main__":
    main()
