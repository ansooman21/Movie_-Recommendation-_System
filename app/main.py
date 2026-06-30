
import os
import shutil
import tempfile
from fastapi import FastAPI, UploadFile, File, HTTPException

from app.schemas import PredictResponse, FaceMatch, HealthResponse
from app.face_engine import identify_faces, _load_index
from app.tmdb_client import get_top_movies, TMDbError
from app.db import init_db

app = FastAPI(
    title="Actor Face Recognition & Movie Recommender",
    description="Upload a photo, get the actor identified and their top 10 movies.",
    version="1.0.0",
)

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}


@app.on_event("startup")
def startup():
    init_db()
    try:
        _load_index() 
    except FileNotFoundError as e:

        print(f"[warning] {e}")


@app.get("/health", response_model=HealthResponse)
def health():
    try:
        _load_index()
        return HealthResponse(status="ok", model_loaded=True)
    except FileNotFoundError:
        return HealthResponse(status="degraded", model_loaded=False)


@app.post("/predict", response_model=PredictResponse)
async def predict(file: UploadFile = File(...)):
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=422,
            detail=f"Unsupported file type '{ext}'. Use jpg, jpeg, or png.",
        )

    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        matches = identify_faces(tmp_path)
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))  # index not built yet
    finally:
        os.remove(tmp_path)

    if not matches:
        raise HTTPException(status_code=422, detail="No face detected in the uploaded image.")

    results = []
    for match in matches:
        if match["actor_name"] is None:
            results.append(FaceMatch(actor_name="unknown", confidence=match["confidence"], movies=[]))
            continue
        try:
            movies = get_top_movies(match["actor_name"])
        except TMDbError:
            movies = []  # recognized the face, but TMDb has no record — don't 500
        results.append(
            FaceMatch(actor_name=match["actor_name"], confidence=match["confidence"], movies=movies)
        )

    return PredictResponse(faces_detected=len(matches), results=results)


@app.get("/movies/{actor_name}")
def movies_by_actor(actor_name: str):
    try:
        movies = get_top_movies(actor_name)
    except TMDbError as e:
        raise HTTPException(status_code=404, detail=str(e))
    return {"actor_name": actor_name, "movies": movies}
