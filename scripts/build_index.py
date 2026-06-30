
import os
import pickle
import numpy as np
import faiss

from app.face_engine import detect_faces, get_embedding
from app.config import FAISS_INDEX_PATH, LABELS_PATH

PHOTOS_DIR = "data/actor_photos"


def build():
    embeddings = []
    labels = []

    actor_dirs = sorted(d for d in os.listdir(PHOTOS_DIR) if os.path.isdir(os.path.join(PHOTOS_DIR, d)))
    if not actor_dirs:
        raise RuntimeError(
            f"No actor folders found in {PHOTOS_DIR}/. "
            f"Create one subfolder per actor, e.g. data/actor_photos/Tom_Hanks/"
        )

    for actor_name in actor_dirs:
        actor_dir = os.path.join(PHOTOS_DIR, actor_name)
        for filename in sorted(os.listdir(actor_dir)):
            img_path = os.path.join(actor_dir, filename)
            try:
                faces = detect_faces(img_path)
                if not faces:
                    print(f"  [skip] no face found in {img_path}")
                    continue
                # Reference photos should have exactly one clear face — take the first.
                vec = get_embedding(faces[0])
                embeddings.append(vec)
                labels.append(actor_name)
                print(f"  [ok] {img_path}")
            except Exception as e:
                print(f"  [error] {img_path}: {e}")

    if not embeddings:
        raise RuntimeError("No embeddings generated — check that data/actor_photos/ has valid images.")

    matrix = np.vstack(embeddings).astype("float32")
    dim = matrix.shape[1]

   
    index = faiss.IndexFlatIP(dim)
    index.add(matrix)

    os.makedirs(os.path.dirname(FAISS_INDEX_PATH), exist_ok=True)
    faiss.write_index(index, FAISS_INDEX_PATH)
    with open(LABELS_PATH, "wb") as f:
        pickle.dump(labels, f)

    print(f"\nIndexed {len(labels)} face vectors across {len(set(labels))} actors.")
    print(f"Saved index  -> {FAISS_INDEX_PATH}")
    print(f"Saved labels -> {LABELS_PATH}")


if __name__ == "__main__":
    build()
