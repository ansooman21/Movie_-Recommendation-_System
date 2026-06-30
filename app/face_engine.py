
import os
import pickle
import numpy as np
import faiss
from deepface import DeepFace
from app.config import (
    FAISS_INDEX_PATH,
    LABELS_PATH,
    RECOGNITION_THRESHOLD,
    DETECTOR_BACKEND,
    RECOGNITION_MODEL,
)

_index = None
_labels = None


def _load_index():
    global _index, _labels
    if _index is None:
        if not os.path.exists(FAISS_INDEX_PATH):
            raise FileNotFoundError(
                f"FAISS index not found at {FAISS_INDEX_PATH}. "
                f"Run `python scripts/build_index.py` first."
            )
        _index = faiss.read_index(FAISS_INDEX_PATH)
        with open(LABELS_PATH, "rb") as f:
            _labels = pickle.load(f)
    return _index, _labels


def get_embedding(face_img: np.ndarray) -> np.ndarray:
    rep = DeepFace.represent(
        img_path=face_img,
        model_name=RECOGNITION_MODEL,
        detector_backend="skip",  # face is already cropped — don't re-detect
        enforce_detection=False,
    )[0]["embedding"]
    vec = np.array(rep, dtype="float32")
    vec /= np.linalg.norm(vec)
    return vec


def detect_faces(image_path):

    faces = DeepFace.extract_faces(
        img_path=image_path,
        detector_backend=DETECTOR_BACKEND,
        enforce_detection=False,
    )
    return [f["face"] for f in faces if f.get("confidence", 1) > 0]


def identify_faces(image_path):

    index, labels = _load_index()
    faces = detect_faces(image_path)

    results = []
    for face in faces:
        vec = get_embedding(face)
        similarities, indices = index.search(np.expand_dims(vec, axis=0), k=1)
        best_score = float(similarities[0][0])
        best_idx = int(indices[0][0])

        if best_score >= RECOGNITION_THRESHOLD:
            results.append({"actor_name": labels[best_idx], "confidence": best_score})
        else:
            results.append({"actor_name": None, "confidence": best_score})

    return results
